# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""RFC 6455 framing and little-endian column transport for the scope viewer."""

from __future__ import annotations

import base64
import hashlib
import json
import struct
from collections.abc import Iterable, Sequence
from email.message import Message
from io import BufferedIOBase

from .controller import CaptureConfigRequest

_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_MESSAGE = 65536
TEXT, BINARY, CLOSE, PING, PONG = 1, 2, 8, 9, 10


def accept_key(headers: Message[str, str]) -> str:
    """Validate an HTTP/1.1 upgrade. No extensions or subprotocols are used."""
    tokens = {
        token.strip().lower()
        for field in headers.get_all("Connection", [])
        for token in field.split(",")
    }
    keys = headers.get_all("Sec-WebSocket-Key", [])
    if (
        "upgrade" not in tokens
        or headers.get("Upgrade", "").lower() != "websocket"
        or headers.get("Sec-WebSocket-Version") != "13"
        or len(keys) != 1
        or len(base64.b64decode(keys[0], validate=True)) != 16
    ):
        raise ValueError("invalid WebSocket upgrade")
    digest = hashlib.sha1(keys[0].encode("ascii") + _GUID, usedforsecurity=False)
    return base64.b64encode(digest.digest()).decode("ascii")


def frame(opcode: int, payload: bytes) -> bytes:
    """A complete unmasked server frame, shared by all matching subscribers."""
    n = len(payload)
    if n < 126:
        header = bytes([128 | opcode, n])
    elif n <= 65535:
        header = struct.pack("!BBH", 128 | opcode, 126, n)
    else:
        header = struct.pack("!BBQ", 128 | opcode, 127, n)
    return header + payload


def _read(stream: BufferedIOBase, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise EOFError
    return data


def _client_frame(stream: BufferedIOBase) -> tuple[int, bool, bytes]:
    head, size = _read(stream, 2)
    opcode = head & 15
    final = bool(head & 128)
    if (
        head & 112
        or not size & 128
        or opcode not in (0, TEXT, BINARY, CLOSE, PING, PONG)
    ):
        raise ValueError
    size &= 127
    if opcode >= CLOSE and (not final or size > 125):
        raise ValueError
    if size >= 126:
        short = size == 126
        size = int.from_bytes(_read(stream, 2 if short else 8), "big")
        if size < (126 if short else 65536) or size >= 1 << 63:
            raise ValueError
    if size > _MAX_MESSAGE:
        raise OverflowError
    mask = _read(stream, 4)
    return (
        opcode,
        final,
        bytes(byte ^ mask[i % 4] for i, byte in enumerate(_read(stream, size))),
    )


def control_replies(stream: BufferedIOBase) -> Iterable[tuple[int, bytes]]:
    """Read a receive-only subscription, handling ping and the close handshake.

    Data messages have no application semantics. Still validate fragmentation,
    UTF-8 and lengths, including control frames between fragments.
    """
    partial = bytearray()
    kind = 0
    try:
        while True:
            opcode, final, data = _client_frame(stream)
            if opcode == CLOSE:
                if data:
                    code = int.from_bytes(data[:2], "big")
                    if not (
                        (1000 <= code <= 1014 and code not in (1004, 1005, 1006))
                        or 3000 <= code <= 4999
                    ):
                        raise ValueError
                    data[2:].decode()
                yield CLOSE, data
                return
            if opcode == PING:
                yield PONG, data
            elif opcode != PONG:
                if bool(kind) == bool(opcode):
                    raise ValueError
                kind = kind or opcode
                partial.extend(data)
                if len(partial) > _MAX_MESSAGE:
                    raise OverflowError
                if final:
                    if kind == TEXT:
                        partial.decode()
                    kind = 0
                    partial.clear()
    except UnicodeDecodeError:
        code = 1007
    except ValueError:
        code = 1002
    except OverflowError:
        code = 1009
    yield CLOSE, struct.pack("!H", code)


def encode_json(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def bulk(metadata: object, rows: int, columns: Iterable[Sequence[float]]) -> bytes:
    """u32 JSON byte length, JSON, then packed f32 columns (before first)."""
    encoded = encode_json(metadata)
    column = struct.Struct(f"<{rows}f")
    return (
        struct.pack("<I", len(encoded))
        + encoded
        + b"".join(column.pack(*values) for values in columns)
    )


def epoch_frame(index: int, metadata: object, values: Sequence[float]) -> bytes:
    """Wire message type 1, u32 epoch, and a single-column bulk payload."""
    return frame(
        BINARY, struct.pack("<BI", 1, index) + bulk(metadata, len(values), [values])
    )


def _object(fields: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("duplicate JSON field")
    return result


def decode_control(body: bytes) -> dict[str, object]:
    request = json.loads(body.decode(), object_pairs_hook=_object)
    if not isinstance(request, dict):
        raise ValueError("expected a JSON object")
    return request


def positive_u32(value: object, name: str) -> int:
    if type(value) is not int or not 1 <= value <= 0xFFFFFFFF:
        raise ValueError(f"{name} must be a positive 32-bit integer")
    return value


def text_field(value: object, name: str, *, optional: bool = False) -> str:
    if (
        not isinstance(value, str)
        or "\0" in value
        or (not optional and not value.strip())
    ):
        raise ValueError(f"invalid {name}")
    value.encode()  # Reject unpaired surrogates before crossing the native boundary.
    return value


def _choice(value: object, name: str, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"invalid {name}")
    return value


_COUNTERS = ("interlocked", "striped", "ring_simd")
_GRANULARITIES = ("entry", "entry_exit")


def capture_request(data: dict[str, object]) -> CaptureConfigRequest:
    if data.keys() - CaptureConfigRequest.__dataclass_fields__.keys():
        raise ValueError("unknown capture field")
    defaults = CaptureConfigRequest(pid=positive_u32(data.get("pid"), "pid"))
    paths = data.get("module_paths", [])
    if not isinstance(paths, list):
        raise ValueError("module_paths must be an array")
    return CaptureConfigRequest(
        pid=defaults.pid,
        capture_backend=_choice(
            data.get("capture_backend", defaults.capture_backend),
            "capture_backend",
            ("hook", "pss", "perf"),
        ),
        counter_mode=_choice(
            data.get("counter_mode", defaults.counter_mode), "counter_mode", _COUNTERS
        ),
        granularity=_choice(
            data.get("granularity", defaults.granularity), "granularity", _GRANULARITIES
        ),
        module_paths=tuple(text_field(path, "module path") for path in paths),
        symbol_filter=text_field(
            data.get("symbol_filter", ""), "symbol_filter", optional=True
        ),
        max_functions=positive_u32(
            data.get("max_functions", defaults.max_functions), "max_functions"
        ),
        epoch_ms=positive_u32(data.get("epoch_ms", defaults.epoch_ms), "epoch_ms"),
    )


def live_config(data: dict[str, object]) -> dict[str, str]:
    options = {"counter_mode": _COUNTERS, "granularity": _GRANULARITIES}
    if not data or data.keys() - options.keys():
        raise ValueError("expected counter_mode or granularity")
    return {key: _choice(value, key, options[key]) for key, value in data.items()}
