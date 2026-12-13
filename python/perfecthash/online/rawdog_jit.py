from __future__ import annotations

import ctypes
import weakref
from array import array
from collections.abc import Buffer, Iterable, Sequence
from pathlib import Path

from perfecthash.discovery import source_checkout_root
from perfecthash.hash_functions import GoodHashFunction
from perfecthash.online.jit import (
    OnlineLibraryNotFoundError,
    _candidate_library_names,
    _check_hresult,
    _coerce_key_array,
    _register_windows_dll_directories,
    _validate_int_key,
    find_default_jit_library_path,
)

_ContextPointer = ctypes.c_void_p
_TablePointer = ctypes.c_void_p

PH_ONLINE_RAWDOG_HASH_ABI_VERSION = 2

PH_ONLINE_RAWDOG_CREATE_FLAG_SORT_KEYS = 1 << 0
PH_ONLINE_RAWDOG_CREATE_FLAG_PRESERVE_KEY_ORDER = 1 << 1
PH_ONLINE_RAWDOG_CREATE_FLAG_KEYS_ARE_SORTED = 1 << 2
PH_ONLINE_RAWDOG_CREATE_FLAG_DISABLE_ODD_SEEDS = 1 << 6

PH_E_NOT_IMPLEMENTED = 0xE0040230 - (1 << 32)

_RAWDOG_JIT_HASH_FUNCTIONS: dict[GoodHashFunction, int] = {
    GoodHashFunction.MultiplyShiftR: 0,
    GoodHashFunction.MultiplyShiftRX: 1,
    GoodHashFunction.Mulshrolate2RX: 2,
    GoodHashFunction.Mulshrolate4RX: 3,
    GoodHashFunction.XorShiftMultiplyRX: 4,
    GoodHashFunction.MultiplyXorShiftMultiplyRX: 5,
}


def _candidate_roots() -> tuple[Path, ...]:
    package_root = source_checkout_root(__file__)
    if package_root is None:
        return ()

    sibling_root = package_root.parent / "perfecthash"
    if sibling_root == package_root:
        return (package_root,)

    return (package_root, sibling_root)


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
            "Loaded PerfectHash shared library predates RawDog hash ABI v2 "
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
            ctypes.c_uint32,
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
    context_value: int | None,
    table_value: int | None,
) -> None:
    if table_value:
        library.PhOnlineRawdogReleaseTable(_TablePointer(table_value))
    if context_value:
        library.PhOnlineRawdogClose(_ContextPointer(context_value))


class RawdogJitTable:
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
            context.value,
            table.value,
        )

    def _ensure_open(self) -> None:
        if self._closed or not self._table:
            raise RuntimeError("Table is closed")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._finalizer.alive:
            self._finalizer.detach()
        _cleanup_rawdog_handles(
            self._library,
            self._context.value,
            self._table.value,
        )
        self._table = _TablePointer()
        self._context = _ContextPointer()

    def index(self, key: int) -> int:
        self._ensure_open()
        validated = _validate_int_key(
            key, max_value=0xFFFFFFFF, range_name="uint32"
        )
        result_index = ctypes.c_uint32()
        result = self._library.PhOnlineRawdogIndex32(
            self._table,
            ctypes.c_uint32(validated),
            ctypes.byref(result_index),
        )
        _check_hresult("PhOnlineRawdogIndex32", result)
        return int(result_index.value)

    def indexes(self, keys: Sequence[int] | Iterable[int] | Buffer) -> list[int]:
        self._ensure_open()
        c_keys, count, _ = _coerce_key_array(
            keys,
            key_size_bytes=4,
            allow_empty=True,
        )
        if count == 0:
            return []

        if hasattr(self._library, "PhOnlineRawdogIndex32Batch"):
            out_array = array("I", [0]) * count
            out_buf = (ctypes.c_uint32 * count).from_buffer(out_array)
            keys_ptr = ctypes.cast(c_keys, ctypes.POINTER(ctypes.c_uint32))
            result = self._library.PhOnlineRawdogIndex32Batch(
                self._table,
                keys_ptr,
                ctypes.c_size_t(count),
                out_buf,
            )
            _check_hresult("PhOnlineRawdogIndex32Batch", result)
            return out_array.tolist()

        keys_ptr = ctypes.cast(c_keys, ctypes.POINTER(ctypes.c_uint32))
        return [self.index(int(keys_ptr[idx])) for idx in range(count)]

    def __enter__(self) -> RawdogJitTable:
        return self

    def __exit__(self, *args: object) -> None:
        del args
        self.close()


def build_rawdog_jit_table(
    keys: Sequence[int] | Iterable[int] | Buffer,
    hash_function: GoodHashFunction,
    *,
    preserve_order: bool = False,
    keys_are_sorted: bool = False,
    disable_odd_seeds: bool = False,
    vector_width: int = 16,
    library_path: str | Path | None = None,
) -> RawdogJitTable:
    if preserve_order and keys_are_sorted:
        raise ValueError("preserve_order and keys_are_sorted are mutually exclusive")

    c_keys, count, keys_snapshot = _coerce_key_array(
        keys,
        key_size_bytes=4,
        allow_empty=False,
    )
    if keys_snapshot is None:
        keys_ptr = ctypes.cast(c_keys, ctypes.POINTER(ctypes.c_uint32))
        key_tuple = tuple(int(keys_ptr[idx]) for idx in range(count))
    else:
        key_tuple = keys_snapshot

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
    result = library.PhOnlineRawdogOpen(ctypes.byref(context))
    _check_hresult("PhOnlineRawdogOpen", result)

    create_flags = 0
    if preserve_order:
        create_flags |= PH_ONLINE_RAWDOG_CREATE_FLAG_PRESERVE_KEY_ORDER
    elif keys_are_sorted:
        create_flags |= PH_ONLINE_RAWDOG_CREATE_FLAG_KEYS_ARE_SORTED
    else:
        create_flags |= PH_ONLINE_RAWDOG_CREATE_FLAG_SORT_KEYS

    if disable_odd_seeds:
        create_flags |= PH_ONLINE_RAWDOG_CREATE_FLAG_DISABLE_ODD_SEEDS

    keys_ptr = ctypes.cast(c_keys, ctypes.POINTER(ctypes.c_uint32))
    table = _TablePointer()

    try:
        if hasattr(library, "PhOnlineRawdogCreateTable32Ex"):
            result = library.PhOnlineRawdogCreateTable32Ex(
                context,
                _RAWDOG_JIT_HASH_FUNCTIONS[hash_function],
                keys_ptr,
                ctypes.c_uint64(count),
                ctypes.c_uint32(create_flags),
                ctypes.byref(table),
            )
            _check_hresult("PhOnlineRawdogCreateTable32Ex", result)
        else:
            if preserve_order or disable_odd_seeds:
                raise NotImplementedError(
                    "Loaded PerfectHash library does not support extended create flags"
                )
            result = library.PhOnlineRawdogCreateTable32(
                context,
                _RAWDOG_JIT_HASH_FUNCTIONS[hash_function],
                keys_ptr,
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
    except Exception:
        if table:
            library.PhOnlineRawdogReleaseTable(table)
        if context:
            library.PhOnlineRawdogClose(context)
        raise

    return RawdogJitTable(
        library=library,
        context=context,
        table=table,
        hash_function=hash_function,
        keys=key_tuple,
        library_path=resolved_library_path,
        preserve_order=preserve_order,
    )


__all__ = [
    "OnlineLibraryNotFoundError",
    "RawdogJitTable",
    "_candidate_library_names",
    "_candidate_roots",
    "build_rawdog_jit_table",
    "find_default_rawdog_jit_library_path",
]
