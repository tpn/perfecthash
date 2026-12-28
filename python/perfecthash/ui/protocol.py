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
