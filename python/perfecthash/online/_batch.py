# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Shared buffer handling for the two online table ABIs."""

from __future__ import annotations

import ctypes
import sys
from array import array
from collections.abc import Buffer, Iterable
from itertools import islice
from typing import Literal, TypeVar, overload


class _PhKey128(ctypes.Structure):
    _fields_ = [("Low", ctypes.c_uint64), ("High", ctypes.c_uint64)]


Keys = Iterable[int] | Buffer
KeyArray = (
    ctypes.Array[ctypes.c_uint32]
    | ctypes.Array[ctypes.c_uint64]
    | ctypes.Array[_PhKey128]
)
BatchMode = Literal["index", "exact", "streaming"]
Out = TypeVar("Out", bound=Buffer)


class _PyBuffer(ctypes.Structure):
    # Stable Py_buffer layout (Python 3.11+). ctypes.from_buffer only
    # accepts writable storage, even for a const input pointer.
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_void_p),
        ("shape", ctypes.c_void_p),
        ("strides", ctypes.c_void_p),
        ("suboffsets", ctypes.c_void_p),
        ("internal", ctypes.c_void_p),
    ]


_get_buffer = ctypes.pythonapi["PyObject_GetBuffer"]
_get_buffer.argtypes = [ctypes.py_object, ctypes.POINTER(_PyBuffer), ctypes.c_int]
_get_buffer.restype = ctypes.c_int
_release_buffer = ctypes.pythonapi["PyBuffer_Release"]
_release_buffer.argtypes = [ctypes.POINTER(_PyBuffer)]
_release_buffer.restype = None


def _validate_int_key(key: object, *, max_value: int, range_name: str) -> int:
    if isinstance(key, bool) or not isinstance(key, int):
        raise TypeError(f"key must be an int, got {type(key).__name__}")
    if key < 0 or key > max_value:
        raise ValueError(f"key out of {range_name} range: {key}")
    return key


def _uint_view(data: Buffer, width: int) -> memoryview:
    view = memoryview(data)
    if view.ndim != 1 or not view.c_contiguous:
        raise ValueError("expected a 1D contiguous buffer")
    # Arrow buffers expose untyped byte storage. The table determines
    # the element width, just as for an explicit memoryview.cast().
    if type(data).__module__ == "pyarrow.lib" and view.format in ("b", "B"):
        if view.nbytes % width:
            raise ValueError("incomplete key in Arrow buffer")
        return view.cast("I" if width == 4 else "Q")

    fmt = view.format
    native = "<" if sys.byteorder == "little" else ">"
    if fmt.startswith(("@", "=", native)):
        fmt = fmt[1:]
    if view.itemsize != width or fmt not in (("I", "L") if width == 4 else ("Q", "L")):
        raise ValueError(f"expected a native uint{width * 8} buffer")
    return view


def _coerce_key_array(
    keys: Keys,
    *,
    key_size_bytes: Literal[4, 8, 16],
    allow_empty: bool = False,
    capacity: int | None = None,
) -> tuple[KeyArray, int, tuple[int, ...] | None]:
    width = key_size_bytes
    snapshot = None
    # Preserve the original iterable-of-integers meaning of byte sequences,
    # including byte arrays and their views. Arrow uses raw packed storage.
    if (
        isinstance(keys, Buffer)
        and not isinstance(keys, (bytes, bytearray))
        and not (isinstance(keys, array) and keys.itemsize == 1)
        and not (
            isinstance(keys, memoryview)
            and keys.ndim == 1
            and keys.c_contiguous
            and keys.itemsize == 1
            and keys.format.lstrip("@=<>!") in ("b", "B")
        )
    ):
        if width == 16:
            raise ValueError("expected an iterable of uint128 integers")
        view = _uint_view(keys, width)
    else:
        if isinstance(keys, memoryview):
            # Python cannot iterate prefixed ctypes formats such as <B.
            # A one-byte element has no byte order. Preserve its signedness.
            keys = keys.cast("b" if keys.format.endswith("b") else "B")
        maximum = (1 << (8 * width)) - 1
        name = f"uint{8 * width}"
        # One extra key proves the output is too short, even for an
        # unbounded iterator. Never exhaust the remainder on that error.
        values = keys if capacity is None else islice(keys, capacity + 1)
        validated = (
            _validate_int_key(k, max_value=maximum, range_name=name) for k in values
        )
        if not allow_empty:
            snapshot = tuple(validated)
        integers = validated if snapshot is None else snapshot
        if width == 16:
            # PH_KEY128 is two native uint64 limbs, low first on every host.
            packed = array(
                "Q",
                (
                    word
                    for key in integers
                    for word in (key & 0xFFFFFFFFFFFFFFFF, key >> 64)
                ),
            )
            count = len(packed) // 2
            if not count and not allow_empty:
                raise ValueError("keys must not be empty")
            return (_PhKey128 * count).from_buffer(packed), count, snapshot
        packed = array("I" if width == 4 else "Q", integers)
        view = memoryview(packed)

    count = len(view)
    if not count and not allow_empty:
        raise ValueError("keys must not be empty")

    kind = ctypes.c_uint32 if width == 4 else ctypes.c_uint64
    buf: KeyArray
    if not count:
        buf = (kind * 0)()
    elif view.readonly:
        export = _PyBuffer()
        _get_buffer(view, ctypes.byref(export), 0)
        try:
            buf = (kind * count).from_address(export.buf)
            # Keep the view's export alive through the entire native call.
            buf.__dict__["_owner"] = view
        finally:
            _release_buffer(ctypes.byref(export))
    else:
        buf = (kind * count).from_buffer(view)
    if ctypes.addressof(buf) % width:
        raise ValueError(f"unaligned uint{8 * width} input")
    return buf, count, snapshot


class IndexBatch:
    """One native dispatch per nonempty contiguous input on current runtimes."""

    def _ensure_open(self) -> None:
        raise NotImplementedError

    def _dispatch_batch(
        self,
        keys: KeyArray,
        count: int,
        out: ctypes.Array[ctypes.c_uint32],
        mode: BatchMode,
    ) -> None:
        raise NotImplementedError

    key_size_bytes: Literal[4, 8, 16]

    def _batch(
        self, keys: Keys, out: Buffer | None, *, mode: BatchMode = "index"
    ) -> tuple[list[int] | Buffer, int]:
        self._ensure_open()
        if out is not None:
            view = _uint_view(out, 4)
            if view.readonly:
                raise ValueError("output buffer must be writable")
            if view and ctypes.addressof(ctypes.c_uint32.from_buffer(view)) % 4:
                raise ValueError("unaligned uint32 output")
        source, count, _ = _coerce_key_array(
            keys,
            key_size_bytes=self.key_size_bytes,
            allow_empty=True,
            capacity=len(view) if out is not None else None,
        )
        if out is None:
            allocated = array("I", [0]) * count
            view = memoryview(allocated)
        if len(view) < count:
            raise ValueError(f"output buffer too small: need at least {count} elements")
        # Stream64 also checks the layout on an empty batch.
        if count or mode == "streaming":
            dest = (ctypes.c_uint32 * count).from_buffer(view)
            src, dst = ctypes.addressof(source), ctypes.addressof(dest)
            if src < dst + ctypes.sizeof(dest) and dst < src + ctypes.sizeof(source):
                raise ValueError("input and output buffers must not overlap")
            self._ensure_open()
            self._dispatch_batch(source, count, dest, mode)
        return (allocated.tolist() if out is None else out), count

    @overload
    def index_many(self, keys: Keys, *, out: None = None) -> list[int]: ...

    @overload
    def index_many(self, keys: Keys, *, out: Out) -> Out: ...

    def index_many(
        self, keys: Keys, *, out: Buffer | None = None
    ) -> list[int] | Buffer:
        """Return unchecked slots as a list or fill and return a uint32 buffer."""
        return self._batch(keys, out)[0]

    def index_into(self, keys: Keys, out: Buffer) -> int:
        if out is None:
            raise TypeError("index_into requires an output buffer")
        return self._batch(keys, out)[1]

    def indexes(self, keys: Keys) -> list[int]:
        return self.index_many(keys)
