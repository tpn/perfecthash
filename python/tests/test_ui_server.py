# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import socket
import struct
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from perfecthash._freethreading import is_gil_enabled
from perfecthash.ui import protocol
from perfecthash.ui.phscope_io import ScopeArtifact, generate_synthetic_phscope
from perfecthash.ui.server import ScopeLiveServer
from perfecthash.ui.tui import ScopeTuiRunner


def _frame(stream: BinaryIO) -> tuple[int, bytes]:
    opcode, size = stream.read(2)
    assert opcode & 128 and not size & 128
    if size >= 126:
        size = int.from_bytes(stream.read(2 if size == 126 else 8), "big")
    data = stream.read(size)
    assert len(data) == size
    return opcode & 15, data


def _masked(opcode: int, data: bytes, final: bool = True) -> bytes:
    return (
        bytes([opcode | (128 if final else 0), 128 | len(data)])
        + b"abcd"
        + bytes(b ^ b"abcd"[i % 4] for i, b in enumerate(data))
    )


@contextmanager
def _websocket(
    server: ScopeLiveServer, grouping: str = "cluster"
) -> Iterator[tuple[socket.socket, BinaryIO]]:
    with (
        socket.create_connection(("127.0.0.1", server.server_port), timeout=15) as sock,
        sock.makefile("rb") as stream,
    ):
        sock.sendall(
            f"GET /ws?grouping={grouping} HTTP/1.1\r\nHost: 127.0.0.1\r\n".encode()
            + b"Connection: keep-alive, Upgrade\r\nUpgrade: websocket\r\n"
            b"Sec-WebSocket-Version: 13\r\n"
            b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
        )
        assert stream.readline().startswith(b"HTTP/1.1 101")
        headers = []
        while (line := stream.readline()) != b"\r\n":
            assert line
            headers.append(line)
        assert b"Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n" in headers
        opcode, payload = _frame(stream)
        assert opcode == protocol.TEXT and json.loads(payload)["type"] == "hello"
        yield sock, stream


def _bulk(data: bytes) -> tuple[dict[str, Any], tuple[float, ...]]:
    size = int.from_bytes(data[:4], "little")
    meta = json.loads(data[4 : 4 + size])
    values = tuple(x for x, in struct.iter_unpack("<f", data[4 + size :]))
    return meta, values


def _get(server: ScopeLiveServer, path: str) -> bytes:
    with urlopen(server.url + path, timeout=15) as response:
        assert response.status == 200 and response.headers["Cache-Control"]
        return bytes(response.read())


def _export(server: ScopeLiveServer, fmt: str) -> bytes:
    request = Request(
        server.url + "/api/export",
        data=json.dumps({"format": fmt}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=15) as response:
        assert response.headers["Content-Disposition"].startswith("attachment;")
        return bytes(response.read())


def test_endpoints() -> None:
    trace = generate_synthetic_phscope(epochs=20)
    with ScopeLiveServer(trace, mode="replay") as server:
        assert b"PerfectHash" in _get(server, "/")
        for asset in ("app.js", "scope.css", "webgl_waterfall.js"):
            assert _get(server, "/assets/" + asset)
        health = json.loads(_get(server, "/api/health"))
        assert health["runtime"]["gil_enabled"] is is_gil_enabled()
        assert health["mode"] == "replay" and health["total_epochs"] == 20
        assert health["modules"] and health["clusters"]
        meta, values = _bulk(_get(server, "/api/waterfall?rows=128&start=3&end=5"))
        assert len(meta["epochs"]) == 2
        assert len(values) == 256 and sum(values[:128]) == trace.meta(3).total_events
        result = json.loads(_get(server, "/api/epoch/12/spikes?top=25"))
        assert len(result["spikes"]) == 25
        spike = result["spikes"][0]
        assert spike["count"] == 50_000
        assert spike["delta"] == spike["count"] - spike["prior_ema"]
        assert int(spike["entry_va"], 16) == trace.functions[spike["ordinal"]].entry_va
        assert (
            _export(server, "lld").splitlines() == _export(server, "msvc").splitlines()
        )
        assert _export(server, "fdata").startswith(b"no_lbr\n1 ")
        for path in (
            "/api/waterfall?rows=-1",
            "/api/waterfall?end=99",
            "/api/diff",
            "/api/epoch/0/spikes?top=0",
            "/assets/../server.py",
            "/api/epoch/200/spikes",
            "/ws",
        ):
            with pytest.raises(HTTPError):
                _get(server, path)
        with pytest.raises(HTTPError):
            _export(server, "other")
        with pytest.raises(RuntimeError):
            server.push_epoch({})


def test_diff() -> None:
    before = generate_synthetic_phscope(epochs=5)
    after = generate_synthetic_phscope(epochs=4, packed=True)
    with ScopeLiveServer(before, after=after, export_callback=str.encode) as server:
        assert json.loads(_get(server, "/api/meta"))["mode"] == "diff"
        meta, values = _bulk(_get(server, "/api/diff?rows=128&grouping=hot"))
        assert len(values) == 128 * 9
        assert len(meta["after"]["epochs"]) == 4
        assert (
            meta["before"]["mean_scatter_ratio"] > meta["after"]["mean_scatter_ratio"]
        )
        assert meta["duration_delta_ns"] == -18_000_000
        spike = json.loads(_get(server, "/api/epoch/1/spikes?side=after"))["spikes"][0]
        assert int(spike["entry_va"], 16) == after.functions[spike["ordinal"]].entry_va
        assert _export(server, "fdata") == b"fdata"


def test_controls() -> None:
    trace = generate_synthetic_phscope(epochs=2)
    with ScopeLiveServer(trace) as server:
        with _websocket(server, "hot") as (sock, stream):
            sock.sendall(
                _masked(1, b"t", False) + _masked(9, b"ping") + _masked(0, b"est")
            )
            assert _frame(stream) == (10, b"ping")
            server.push_epoch({1: 80})
            opcode, payload = _frame(stream)
            assert opcode == 2
            _, column = _bulk(payload[5:])
            _, bulk = _bulk(
                _get(server, "/api/waterfall?start=2&grouping=hot&anchor=2")
            )
            assert column == bulk
            sock.sendall(_masked(8, b"\x03\xe8"))
            assert _frame(stream) == (8, b"\x03\xe8")
        with _websocket(server) as (sock, stream):
            sock.sendall(b"\x81\x00")
            assert _frame(stream) == (8, b"\x03\xea")
    assert server.client_count == 0
    server.stop()


@pytest.mark.parametrize(
    ("message", "code"),
    [
        (b"\x09\x80", 1002),
        (_masked(8, b"x"), 1002),
        (_masked(1, b"\xff"), 1007),
        (b"\x82\xff" + (65537).to_bytes(8, "big"), 1009),
        (_masked(0, b"foo"), 1002),
        (_masked(8, b"\x03\xed"), 1002),
    ],
)
def test_malformed(message: bytes, code: int) -> None:
    assert list(protocol.control_replies(io.BytesIO(message))) == [
        (8, struct.pack("!H", code))
    ]


def test_concurrent_stream(tmp_path: Path) -> None:
    """Sixteen producers, eight wire readers and a simultaneous terminal."""
    path = tmp_path / "test.phscope"
    trace = generate_synthetic_phscope(path, epochs=10, functions=512)
    start = len(trace)
    barrier = threading.Barrier(24, timeout=20)
    writes = 8

    with (
        ScopeArtifact.open(path) as replay,
        ScopeLiveServer(trace, workers=16) as server,
    ):

        def read() -> list[bytes]:
            with _websocket(server) as (_, stream):
                barrier.wait()
                frames = []
                for index in range(start, start + 16 * writes):
                    opcode, payload = _frame(stream)
                    assert opcode == 2 and struct.unpack("<BI", payload[:5]) == (
                        1,
                        index,
                    )
                    meta, values = _bulk(payload[5:])
                    assert len(values) == server.rows
                    assert (
                        sum(values)
                        == meta["total_events"]
                        == trace.meta(index).total_events
                    )
                    assert meta["active_functions"] == 256
                    frames.append(payload)
                return frames

        def write(worker: int) -> list[int]:
            barrier.wait()
            indices = []
            for i in range(writes):
                counts = dict.fromkeys(range(256), worker * writes + i + 1)
                indices.append(server.push_epoch(counts, phase_id=worker))
                epoch = (worker + i) % start
                (column,) = replay.waterfall(
                    128, epoch, epoch + 1, executor=server.executor
                )
                assert sum(column) == replay.meta(epoch).total_events
                assert replay.counts(epoch) == trace.counts(epoch)
            meta, _ = _bulk(_get(server, "/api/waterfall?start=0&end=10"))
            assert len(meta["epochs"]) == 10
            return indices

        output = io.StringIO()
        tui = ScopeTuiRunner(trace, output=output, interactive=False)
        tui.start()
        try:
            with ThreadPoolExecutor(24) as pool:
                readers = [pool.submit(read) for _ in range(8)]
                results = list(pool.map(write, range(16)))
                assert sorted(i for part in results for i in part) == list(
                    range(start, start + 16 * writes)
                )
                reference = readers[0].result()
                assert all(reader.result() == reference for reader in readers)
                assert len(server.recent_frames()) == len(reference)
        finally:
            tui.stop()
        assert tui.frames_rendered and "\x1b[?1049l" in output.getvalue()
    assert server.client_count == 0


def test_stop_while_subscribed() -> None:
    with (
        ScopeLiveServer(generate_synthetic_phscope(epochs=0)) as server,
        _websocket(server) as (_, stream),
    ):
        assert server.client_count == 1
        server.stop()
        assert server.client_count == 0
        assert not stream.read(1)
        with pytest.raises(RuntimeError):
            server.push_epoch({})


def test_upgrade_rejects_foreign_origin_and_bad_key() -> None:
    with ScopeLiveServer(generate_synthetic_phscope(epochs=0)) as server:
        for origin, key, status in (
            ("https://example.org", "dGhlIHNhbXBsZSBub25jZQ==", 403),
            (server.url, "invalid", 400),
        ):
            request = Request(
                server.url + "/ws",
                headers={
                    "Origin": origin,
                    "Upgrade": "websocket",
                    "Sec-WebSocket-Key": key,
                    "Sec-WebSocket-Version": "13",
                },
            )
            with pytest.raises(HTTPError) as error:
                urlopen(request, timeout=5)
            assert error.value.code == status


def test_export_selects_one_image() -> None:
    from perfecthash.ui.phscope_io import FunctionRecord, ModuleRecord

    trace = ScopeArtifact(
        [ModuleRecord(0, 4096, "main"), ModuleRecord(4096, 4096, "library")],
        [FunctionRecord(0, 16, 0, "parse"), FunctionRecord(4096, 16, 1, "parse")],
    )
    trace.append_epoch([11, 55])
    with ScopeLiveServer(trace) as server:
        assert json.loads(_get(server, "/api/meta"))["export_modules"]
        for module, count in enumerate((11, 55)):
            request = Request(
                server.url + "/api/export",
                data=json.dumps({"format": "fdata", "module_index": module}).encode(),
            )
            with urlopen(request, timeout=10) as response:
                assert response.read() == f"no_lbr\n1 parse 0 {count}\n".encode()
        with pytest.raises(HTTPError, match="400"):
            _export(server, "lld")
