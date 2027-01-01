# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Buffer, Iterable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Literal

from perfecthash.hash_functions import GoodHashFunction
from perfecthash.online._batch import (
    BatchMode,
    IndexBatch,
    KeyArray,
    _coerce_key_array,
    _validate_int_key,
)
from perfecthash.online.jit import (
    OnlineLibraryNotFoundError,
    _check_hresult,
    _register_windows_dll_directories,
    find_default_jit_library_path,
)

_ContextPointer = ctypes.c_void_p
_TablePointer = ctypes.c_void_p

PH_ONLINE_RAWDOG_HASH_ABI_VERSION = 3
PH_E_NOT_IMPLEMENTED = 0xE0040230 - (1 << 32)

_RAWDOG_JIT_HASH_FUNCTIONS: dict[GoodHashFunction, int] = {
    GoodHashFunction.MultiplyShiftR: 0,
    GoodHashFunction.MultiplyShiftRX: 1,
    GoodHashFunction.Mulshrolate2RX: 2,
    GoodHashFunction.Mulshrolate4RX: 3,
    GoodHashFunction.XorShiftMultiplyRX: 4,
    GoodHashFunction.MultiplyXorShiftMultiplyRX: 5,
}


class _RawdogCreateFlags(ctypes.Structure):
    """Bit fields of PH_ONLINE_RAWDOG_CREATE_FLAGS, passed by pointer."""

    _fields_ = [
        ("SortKeys", ctypes.c_uint32, 1),
        ("PreserveKeyOrder", ctypes.c_uint32, 1),
        ("KeysAreSorted", ctypes.c_uint32, 1),
        ("NoAssigned16", ctypes.c_uint32, 1),
        ("Bipartite", ctypes.c_uint32, 1),
        ("FastRange", ctypes.c_uint32, 1),
        ("DisableOddSeeds", ctypes.c_uint32, 1),
        ("Unused", ctypes.c_uint32, 25),
    ]


def find_default_rawdog_jit_library_path() -> Path | None:
    return find_default_jit_library_path()


def _load_library(library_path: Path | None = None) -> ctypes.CDLL:
    candidate = library_path or find_default_rawdog_jit_library_path()
    if candidate is None:
        raise OnlineLibraryNotFoundError(
            "Unable to locate a PerfectHash shared library. "
            "Set PERFECTHASH_LIBRARY_PATH or build the C library first."
        )
    if not candidate.is_file():
        raise OnlineLibraryNotFoundError(
            f"PerfectHash shared library not found: {candidate}"
        )

    resolved = candidate.resolve()
    _register_windows_dll_directories(resolved.parent)
    library = ctypes.CDLL(str(resolved))
    version_fn = getattr(library, "PhOnlineRawdogGetHashAbiVersion", None)
    if version_fn is None:
        raise OnlineLibraryNotFoundError(
            "Loaded PerfectHash shared library predates RawDog hash ABI "
            f"v{PH_ONLINE_RAWDOG_HASH_ABI_VERSION} "
            "(missing PhOnlineRawdogGetHashAbiVersion); rebuild the native library."
        )
    version_fn.argtypes = []
    version_fn.restype = ctypes.c_uint32
    abi_version = int(version_fn())
    if abi_version != PH_ONLINE_RAWDOG_HASH_ABI_VERSION:
        raise OnlineLibraryNotFoundError(
            "Loaded PerfectHash shared library reports RawDog hash ABI "
            f"v{abi_version}, expected v{PH_ONLINE_RAWDOG_HASH_ABI_VERSION}; "
            "rebuild the native library."
        )
    library.PhOnlineRawdogOpen.argtypes = [ctypes.POINTER(_ContextPointer)]
    library.PhOnlineRawdogOpen.restype = ctypes.c_int32

    library.PhOnlineRawdogClose.argtypes = [_ContextPointer]
    library.PhOnlineRawdogClose.restype = None

    library.PhOnlineRawdogCreateTable32.argtypes = [
        _ContextPointer,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint64,
        ctypes.POINTER(_TablePointer),
    ]
    library.PhOnlineRawdogCreateTable32.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineRawdogCreateTable32Ex"):
        library.PhOnlineRawdogCreateTable32Ex.argtypes = [
            _ContextPointer,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint64,
            ctypes.POINTER(_RawdogCreateFlags),
            ctypes.POINTER(_TablePointer),
        ]
        library.PhOnlineRawdogCreateTable32Ex.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineRawdogCompileTable"):
        library.PhOnlineRawdogCompileTable.argtypes = [
            _ContextPointer,
            _TablePointer,
            ctypes.c_uint32,
            ctypes.c_int32,
        ]
        library.PhOnlineRawdogCompileTable.restype = ctypes.c_int32

    library.PhOnlineRawdogIndex32.argtypes = [
        _TablePointer,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    library.PhOnlineRawdogIndex32.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineRawdogIndex32Batch"):
        library.PhOnlineRawdogIndex32Batch.argtypes = [
            _TablePointer,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        library.PhOnlineRawdogIndex32Batch.restype = ctypes.c_int32

    library.PhOnlineRawdogReleaseTable.argtypes = [_TablePointer]
    library.PhOnlineRawdogReleaseTable.restype = None

    return library


def _cleanup_rawdog_handles(
    library: ctypes.CDLL,
    context: _ContextPointer,
    table: _TablePointer,
) -> None:
    # Construction can be interrupted after the finalizer is registered.
    # Both cleanup paths share these handles and release them only once.
    table_value, context_value = table.value, context.value
    table.value = context.value = None
    try:
        if table_value:
            library.PhOnlineRawdogReleaseTable(_TablePointer(table_value))
    finally:
        if context_value:
            library.PhOnlineRawdogClose(_ContextPointer(context_value))


class RawdogJitTable(IndexBatch):
    key_size_bytes: Literal[4, 8] = 4

    def __init__(
        self,
        *,
        library: ctypes.CDLL,
        context: _ContextPointer,
        table: _TablePointer,
        hash_function: GoodHashFunction,
        keys: Sequence[int],
        library_path: Path,
        preserve_order: bool = False,
    ) -> None:
        self._library = library
        self._context = context
        self._table = table
        self._closed = False
        self.hash_function = hash_function
        self.keys = tuple(keys)
        self.library_path = library_path
        self.preserve_order = preserve_order
        self._finalizer = weakref.finalize(
            self,
            _cleanup_rawdog_handles,
            library,
            context,
            table,
        )

    def _ensure_open(self) -> None:
        if self._closed or not self._table:
            raise RuntimeError("Table is closed")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._finalizer()

    def index(self, key: int) -> int:
        self._ensure_open()
        validated = _validate_int_key(key, max_value=0xFFFFFFFF, range_name="uint32")
        result_index = ctypes.c_uint32()
        result = self._library.PhOnlineRawdogIndex32(
            self._table,
            ctypes.c_uint32(validated),
            ctypes.byref(result_index),
        )
        _check_hresult("PhOnlineRawdogIndex32", result)
        return int(result_index.value)

    def _dispatch_batch(
        self,
        keys: KeyArray,
        count: int,
        out: ctypes.Array[ctypes.c_uint32],
        mode: BatchMode,
    ) -> None:
        if hasattr(self._library, "PhOnlineRawdogIndex32Batch"):
            result = self._library.PhOnlineRawdogIndex32Batch(
                self._table, keys, count, out
            )
            _check_hresult("PhOnlineRawdogIndex32Batch", result)
        else:
            for idx, key in enumerate(keys):
                out[idx] = self.index(key)

    def __enter__(self) -> RawdogJitTable:
        return self

    def __exit__(self, *args: object) -> None:
        del args
        self.close()


def build_rawdog_jit_table(
    keys: Sequence[int] | Iterable[int] | Buffer,
    hash_function: GoodHashFunction = GoodHashFunction.XorShiftMultiplyRX,
    *,
    preserve_order: bool = False,
    keys_are_sorted: bool = False,
    bipartite: bool = False,
    fast_range: bool | None = None,
    disable_odd_seeds: bool = False,
    vector_width: int = 16,
    library_path: str | Path | None = None,
) -> RawdogJitTable:
    """Build a 32-bit CHM table via the RawDog API with automatic FastRange."""
    if preserve_order and keys_are_sorted:
        raise ValueError("preserve_order and keys_are_sorted are mutually exclusive")

    c_keys, count, keys_snapshot = _coerce_key_array(
        keys,
        key_size_bytes=4,
        allow_empty=False,
    )
    key_tuple = tuple(c_keys) if keys_snapshot is None else keys_snapshot

    resolved_library_path: Path
    if library_path is not None:
        resolved_library_path = Path(library_path).expanduser().resolve()
    else:
        discovered_library_path = find_default_rawdog_jit_library_path()
        if discovered_library_path is None:
            raise OnlineLibraryNotFoundError(
                "Unable to locate a PerfectHash shared library. "
                "Set PERFECTHASH_LIBRARY_PATH or build the C library first."
            )
        resolved_library_path = discovered_library_path

    library = _load_library(resolved_library_path)

    context = _ContextPointer()
    create_flags = _RawdogCreateFlags()
    if preserve_order:
        create_flags.PreserveKeyOrder = 1
    elif keys_are_sorted:
        create_flags.KeysAreSorted = 1
    else:
        create_flags.SortKeys = 1

    create_ex = getattr(library, "PhOnlineRawdogCreateTable32Ex", None)
    if fast_range is None:
        fast_range = create_ex is not None and not bipartite
    if fast_range:
        create_flags.FastRange = 1
    elif bipartite:
        create_flags.Bipartite = 1
    if disable_odd_seeds:
        create_flags.DisableOddSeeds = 1

    table = _TablePointer()

    try:
        result = library.PhOnlineRawdogOpen(ctypes.byref(context))
        _check_hresult("PhOnlineRawdogOpen", result)

        if create_ex is not None:
            result = create_ex(
                context,
                _RAWDOG_JIT_HASH_FUNCTIONS[hash_function],
                c_keys,
                ctypes.c_uint64(count),
                ctypes.byref(create_flags),
                ctypes.byref(table),
            )
            _check_hresult("PhOnlineRawdogCreateTable32Ex", result)
        else:
            if preserve_order or disable_odd_seeds or fast_range or bipartite:
                raise NotImplementedError(
                    "Loaded PerfectHash library does not support extended create flags"
                )
            if keys_are_sorted and any(a >= b for a, b in pairwise(key_tuple)):
                raise ValueError("keys_are_sorted requires strictly ascending keys")
            result = library.PhOnlineRawdogCreateTable32(
                context,
                _RAWDOG_JIT_HASH_FUNCTIONS[hash_function],
                c_keys,
                ctypes.c_uint64(count),
                ctypes.byref(table),
            )
            _check_hresult("PhOnlineRawdogCreateTable32", result)

        if hasattr(library, "PhOnlineRawdogCompileTable"):
            compile_result = library.PhOnlineRawdogCompileTable(
                context,
                table,
                ctypes.c_uint32(vector_width),
                ctypes.c_int32(0),
            )
            # Allow graceful scalar fallback when RawDog returns
            # PH_E_NOT_IMPLEMENTED for a requested vector width or target ISA.
            if compile_result not in (0, PH_E_NOT_IMPLEMENTED):
                _check_hresult("PhOnlineRawdogCompileTable", compile_result)

        return RawdogJitTable(
            library=library,
            context=context,
            table=table,
            hash_function=hash_function,
            keys=key_tuple,
            library_path=resolved_library_path,
            preserve_order=preserve_order,
        )
    except BaseException:
        _cleanup_rawdog_handles(library, context, table)
        raise


__all__ = [
    "OnlineLibraryNotFoundError",
    "RawdogJitTable",
    "build_rawdog_jit_table",
    "find_default_rawdog_jit_library_path",
]
