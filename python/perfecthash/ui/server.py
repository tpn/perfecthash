# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Threaded scope viewer. Serve trusted captures on a local or private network."""

from __future__ import annotations

import contextlib
import json
import queue
import re
import socket
import threading
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
from pathlib import Path
from types import TracebackType
from typing import Self
from urllib.parse import parse_qsl, urlsplit

from perfecthash._freethreading import (
    ParallelChunkExecutor,
    RuntimeThreadingInfo,
    require_free_threading,
)

from . import protocol
from .phscope_io import BandLayout, Counts, ScopeArtifact, diff_phscope

_ASSETS = {
    "index.html": "text/html",
    "app.js": "text/javascript",
    "webgl_waterfall.js": "text/javascript",
    "scope.css": "text/css",
}
_DOWNLOAD = {"lld": "symbols.order", "msvc": "symbols.txt", "fdata": "scope.fdata"}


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

    def export(self, fmt: str, *, module_index: int | None = None) -> bytes:
        """Export a single image. A custom callback owns target selection."""
        if fmt not in _DOWNLOAD:
            raise ValueError("unsupported export format")
        if self._export_callback is not None:
            if module_index is not None:
                raise ValueError("custom exporter owns module selection")
            return self._export_callback(fmt)
        if module_index is None:
            if len(self.artifact.modules) > 1:
                raise ValueError("select a module for export")
            module_index = 0
        elif not 0 <= module_index < len(self.artifact.modules):
            raise ValueError("invalid module index")
        return _export(self.artifact, fmt, module_index)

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
        # The hello and registration share the publish lock, so every later
        # epoch arrives after the hello. Clients discard overlap with bulk GET.
        end = len(self.artifact)
        anchor = end if grouping == "hot" else None
        layout = self.artifact.layout(self.rows, grouping, end=end)
        client = _Subscriber(connection, anchor, layout)
        with self._publish:
            if self._closed:
                raise ConnectionAbortedError
            end = len(self.artifact)
            hello = {
                "type": "hello",
                "total_epochs": end,
                "rows": self.rows,
                "anchor": anchor if anchor is not None else end,
            }
            client.enqueue(protocol.frame(protocol.TEXT, protocol.encode_json(hello)))
            with self._registry:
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

    def metadata(self) -> dict[str, object]:
        trace = self.artifact
        n = len(trace)
        scatter = [trace.meta(i).scatter_ratio for i in range(n)]
        clusters = Counter((f.module_index, f.cluster_id) for f in trace.functions)
        return {
            "runtime": self.runtime.model_dump(),
            "mode": self.mode,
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

    def waterfall(self, params: dict[str, str], rows: int, grouping: str) -> bytes:
        trace = self.artifact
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
            "epochs": [_epoch(trace, i) for i in range(start, end)],
        }
        return protocol.bulk(meta, rows, columns)

    def diff(self, rows: int, grouping: str) -> bytes:
        if self.after is None:
            raise ValueError("diff requires two captures")
        report = diff_phscope(
            self.artifact,
            self.after,
            rows=rows,
            grouping=grouping,
            executor=self.executor,
        )
        before = asdict(report.before)
        after = asdict(report.after)
        before["epochs"] = [
            _epoch(self.artifact, i) for i in range(len(report.before_matrix))
        ]
        after["epochs"] = [
            _epoch(self.after, i) for i in range(len(report.after_matrix))
        ]
        meta = {
            "rows": rows,
            "row_labels": report.row_labels,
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
    ) -> None:
        self.send_response(200)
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

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        return origin is None or origin == "http://" + self.headers.get("Host", "")

    def do_POST(self) -> None:
        self.close_connection = True
        if self.path != "/api/export":
            self.send_error(404)
            return
        if not self._same_origin():
            self.send_error(403)
            return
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
            body = self.server.export(fmt, module_index=module)
        except (ValueError, RecursionError):
            self.send_error(400, "invalid export request")
            return
        except Exception:
            self.send_error(500, "export failed")
            return
        self._reply(body, "application/octet-stream", filename=_DOWNLOAD[fmt])

    def do_GET(self) -> None:
        self.close_connection = True
        try:
            self._get()
        except (ValueError, IndexError):
            self.send_error(400, "invalid scope request")

    def _get(self) -> None:
        url = urlsplit(self.path)
        path = url.path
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
                self.server.waterfall(params, rows, grouping),
                "application/octet-stream",
            )
            return
        elif path == "/api/diff":
            self._reply(self.server.diff(rows, grouping), "application/octet-stream")
            return
        elif match := re.fullmatch(r"/api/epoch/(\d+)/spikes", path):
            index = int(match[1])
            top = int(params.get("top", "25"))
            side = params.get("side", "before")
            trace = self.server.after if side == "after" else self.server.artifact
            if trace is None or side not in ("before", "after") or not 1 <= top <= 1024:
                raise ValueError
            if index < len(trace):
                spikes = [
                    {**asdict(s), "entry_va": hex(s.entry_va)}
                    for s in trace.spikes(index, top)
                ]
                self._reply(
                    protocol.encode_json(
                        {"epoch": _epoch(trace, index), "spikes": spikes}
                    )
                )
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
        client = self.server.subscribe(self.connection, grouping)
        client.thread.start()
        try:
            for opcode, payload in protocol.control_replies(self.rfile):
                client.enqueue(protocol.frame(opcode, payload))
        except (EOFError, OSError):
            client.disconnect()
        finally:
            self.server.unsubscribe(client)
