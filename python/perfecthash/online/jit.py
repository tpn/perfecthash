from __future__ import annotations

import ctypes
import os
import sys
import weakref
from array import array
from collections.abc import Buffer, Iterable, Sequence
from pathlib import Path
from typing import Literal

from perfecthash.discovery import installed_library_dirs, source_checkout_root
from perfecthash.hash_functions import GoodHashFunction

_ContextPointer = ctypes.c_void_p
_TablePointer = ctypes.c_void_p

PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS = 1 << 0
PH_ONLINE_JIT_CREATE_FLAG_PRESERVE_KEY_ORDER = 1 << 1
PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED = 1 << 2
PH_ONLINE_JIT_CREATE_FLAG_NO_ASSIGNED16 = 1 << 3
PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE = 1 << 4
PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE = 1 << 5
PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT = 1 << 6
PH_ONLINE_JIT_CREATE_FLAG_DISABLE_ODD_SEEDS = 1 << 7

PH_ONLINE_JIT_COMPILE_FLAG_STRICT_VECTOR_WIDTH = 1 << 0
PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH = 1 << 1
PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH = 1 << 2

PH_E_NOT_IMPLEMENTED = 0xE0040230 - (1 << 32)
PH_E_LLVM_BACKEND_NOT_FOUND = 0xE004041C - (1 << 32)
_EXPECTED_AUTO_COMPILE_FALLBACK_RESULTS = (
    PH_E_NOT_IMPLEMENTED,
    PH_E_LLVM_BACKEND_NOT_FOUND,
)

PH_ONLINE_JIT_BACKEND_AUTO = 0
PH_ONLINE_JIT_BACKEND_RAWDOG_JIT = 1
PH_ONLINE_JIT_BACKEND_LLVM_JIT = 2

PH_ONLINE_JIT_MAX_ISA_AUTO = 0

_JIT_HASH_FUNCTIONS: dict[GoodHashFunction, int] = {
    GoodHashFunction.MultiplyShiftR: 0,
    GoodHashFunction.MultiplyShiftRX: 1,
    GoodHashFunction.Mulshrolate2RX: 2,
    GoodHashFunction.Mulshrolate4RX: 3,
    GoodHashFunction.XorShiftMultiplyRX: 4,
    GoodHashFunction.MultiplyXorShiftMultiplyRX: 5,
}

_WINDOWS_DLL_DIR_HANDLES: list[object] = []
_REGISTERED_WINDOWS_DLL_DIRS: set[Path] = set()


class OnlineLibraryNotFoundError(RuntimeError):
    pass


class _PhOnlineJitTableInfo(ctypes.Structure):
    _fields_ = [
        ("KeySizeInBytes", ctypes.c_uint32),
        ("OriginalKeySizeInBytes", ctypes.c_uint32),
        ("AssignedElementSizeInBytes", ctypes.c_uint32),
        ("HashFunctionId", ctypes.c_uint32),
        ("MaskFunctionId", ctypes.c_uint32),
        ("HashMask", ctypes.c_uint32),
        ("IndexMask", ctypes.c_uint32),
        ("Seed1", ctypes.c_uint32),
        ("Seed2", ctypes.c_uint32),
        ("Seed3", ctypes.c_uint32),
        ("Seed4", ctypes.c_uint32),
        ("Seed5", ctypes.c_uint32),
        ("NumberOfKeys", ctypes.c_uint64),
        ("NumberOfTableElements", ctypes.c_uint64),
        ("DownsizeBitmap", ctypes.c_uint64),
    ]


class _PhOnlineJitTableMetrics(ctypes.Structure):
    _fields_ = [
        ("SizeOfStruct", ctypes.c_uint32),
        ("AlgorithmId", ctypes.c_uint32),
        ("HashFunctionId", ctypes.c_uint32),
        ("MaskFunctionId", ctypes.c_uint32),
        ("AssignedElementSizeInBytes", ctypes.c_uint32),
        ("Flags", ctypes.c_uint32),
        ("NumberOfKeys", ctypes.c_uint64),
        ("NumberOfTableElements", ctypes.c_uint64),
        ("TableDataSizeInBytes", ctypes.c_uint64),
        ("NumberOfAttempts", ctypes.c_uint64),
        ("NumberOfFailedAttempts", ctypes.c_uint64),
        ("NumberOfSolutionsFound", ctypes.c_uint64),
        ("NumberOfTableResizeEvents", ctypes.c_uint64),
        ("TotalNumberOfAttemptsWithSmallerTableSizes", ctypes.c_uint64),
    ]


class _PhOnlineJitVerify(ctypes.Structure):
    _fields_ = [
        ("SizeOfStruct", ctypes.c_uint32),
        ("Reserved", ctypes.c_uint32),
        ("NumberOfSlots", ctypes.c_size_t),
        ("Keys", ctypes.c_void_p),
        ("Rows", ctypes.POINTER(ctypes.c_uint32)),
        ("Entries", ctypes.c_void_p),
        ("Tags", ctypes.POINTER(ctypes.c_uint8)),
    ]


def _candidate_library_names() -> tuple[str, ...]:
    if sys.platform == "win32":
        return (
            "PerfectHashOnlineCore.dll",
            "PerfectHashOnline.dll",
            "PerfectHash.dll",
        )

    if sys.platform == "darwin":
        return (
            "libPerfectHashOnlineCore.dylib",
            "libPerfectHashOnline.dylib",
            "libPerfectHash.dylib",
        )

    return (
        "libPerfectHashOnlineCore.so",
        "libPerfectHashOnline.so",
        "libPerfectHash.so",
    )


def _candidate_roots() -> tuple[Path, ...]:
    package_root = source_checkout_root(__file__)
    if package_root is None:
        return ()

    sibling_root = package_root.parent / "perfecthash"
    if sibling_root == package_root:
        return (package_root,)

    return (package_root, sibling_root)


def _register_windows_dll_directories(extra_dir: Path | None = None) -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return

    dirs: list[Path] = []
    if extra_dir is not None:
        dirs.append(extra_dir)
    dirs.extend(installed_library_dirs())

    for directory in dirs:
        if not directory.is_dir():
            continue
        resolved = directory.resolve()
        if resolved in _REGISTERED_WINDOWS_DLL_DIRS:
            continue
        try:
            handle = os.add_dll_directory(str(resolved))
        except OSError:
            continue
        _REGISTERED_WINDOWS_DLL_DIRS.add(resolved)
        _WINDOWS_DLL_DIR_HANDLES.append(handle)


PH_ONLINE_JIT_HASH_ABI_VERSION = 2


def find_default_jit_library_path(*, prefer_full: bool = False) -> Path | None:
    for env_name in ("PERFECTHASH_LIBRARY_PATH", "PERFECTHASH_LIB_PATH"):
        env_value = os.environ.get(env_name)
        if env_value:
            candidate = Path(env_value).expanduser()
            if candidate.is_file():
                return candidate.resolve()

    library_names = _candidate_library_names()
    if prefer_full:
        library_names = tuple(reversed(library_names))

    for directory in installed_library_dirs():
        for library_name in library_names:
            candidate = directory / library_name
            if candidate.is_file():
                return candidate.resolve()

    for root in _candidate_roots():
        for library_name in library_names:
            for candidate in sorted(root.glob(f"build*/lib/{library_name}")):
                if candidate.is_file():
                    return candidate.resolve()

            direct_candidate = root / "build" / "lib" / library_name
            if direct_candidate.is_file():
                return direct_candidate.resolve()

    return None


def _bind_jit_library(library: ctypes.CDLL) -> ctypes.CDLL:
    version_fn = getattr(library, "PhOnlineJitGetHashAbiVersion", None)
    if version_fn is None:
        raise OnlineLibraryNotFoundError(
            "Loaded PerfectHash shared library predates hash ABI v2 "
            "(missing PhOnlineJitGetHashAbiVersion); rebuild the native library."
        )
    version_fn.argtypes = []
    version_fn.restype = ctypes.c_uint32
    abi_version = int(version_fn())
    if abi_version != PH_ONLINE_JIT_HASH_ABI_VERSION:
        raise OnlineLibraryNotFoundError(
            f"Loaded PerfectHash shared library reports hash ABI v{abi_version}, "
            f"expected v{PH_ONLINE_JIT_HASH_ABI_VERSION}; rebuild the native library."
        )

    library.PhOnlineJitOpen.argtypes = [ctypes.POINTER(_ContextPointer)]
    library.PhOnlineJitOpen.restype = ctypes.c_int32

    library.PhOnlineJitClose.argtypes = [_ContextPointer]
    library.PhOnlineJitClose.restype = None

    library.PhOnlineJitCreateTable32.argtypes = [
        _ContextPointer,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint64,
        ctypes.POINTER(_TablePointer),
    ]
    library.PhOnlineJitCreateTable32.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitCreateTable32Ex"):
        library.PhOnlineJitCreateTable32Ex.argtypes = [
            _ContextPointer,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(_TablePointer),
        ]
        library.PhOnlineJitCreateTable32Ex.restype = ctypes.c_int32

    library.PhOnlineJitCreateTable64.argtypes = [
        _ContextPointer,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint64,
        ctypes.POINTER(_TablePointer),
    ]
    library.PhOnlineJitCreateTable64.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitCreateTable64Ex"):
        library.PhOnlineJitCreateTable64Ex.argtypes = [
            _ContextPointer,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(_TablePointer),
        ]
        library.PhOnlineJitCreateTable64Ex.restype = ctypes.c_int32

    library.PhOnlineJitCompileTableEx.argtypes = [
        _ContextPointer,
        _TablePointer,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    library.PhOnlineJitCompileTableEx.restype = ctypes.c_int32

    library.PhOnlineJitGetTableInfo.argtypes = [
        _TablePointer,
        ctypes.POINTER(_PhOnlineJitTableInfo),
    ]
    library.PhOnlineJitGetTableInfo.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitGetTableMetrics"):
        library.PhOnlineJitGetTableMetrics.argtypes = [
            _TablePointer,
            ctypes.POINTER(_PhOnlineJitTableMetrics),
        ]
        library.PhOnlineJitGetTableMetrics.restype = ctypes.c_int32

    library.PhOnlineJitIndex32.argtypes = [
        _TablePointer,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    library.PhOnlineJitIndex32.restype = ctypes.c_int32

    library.PhOnlineJitIndex64.argtypes = [
        _TablePointer,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    library.PhOnlineJitIndex64.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitIndex32Batch"):
        library.PhOnlineJitIndex32Batch.argtypes = [
            _TablePointer,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        library.PhOnlineJitIndex32Batch.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitIndex64Batch"):
        library.PhOnlineJitIndex64Batch.argtypes = [
            _TablePointer,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        library.PhOnlineJitIndex64Batch.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitIndex32BatchPrefetch"):
        library.PhOnlineJitIndex32BatchPrefetch.argtypes = [
            _TablePointer,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        library.PhOnlineJitIndex32BatchPrefetch.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitIndex64BatchPrefetch"):
        library.PhOnlineJitIndex64BatchPrefetch.argtypes = [
            _TablePointer,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        library.PhOnlineJitIndex64BatchPrefetch.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitLookupExact32"):
        library.PhOnlineJitLookupExact32.argtypes = [
            _TablePointer,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(_PhOnlineJitVerify),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        library.PhOnlineJitLookupExact32.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitLookupExact64"):
        library.PhOnlineJitLookupExact64.argtypes = [
            _TablePointer,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(_PhOnlineJitVerify),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        library.PhOnlineJitLookupExact64.restype = ctypes.c_int32

    library.PhOnlineJitReleaseTable.argtypes = [_TablePointer]
    library.PhOnlineJitReleaseTable.restype = None

    return library


def _load_jit_library(
    library_path: Path | None = None,
    *,
    prefer_full: bool = False,
) -> tuple[ctypes.CDLL, Path]:
    candidate = library_path or find_default_jit_library_path(prefer_full=prefer_full)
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
    library = _bind_jit_library(ctypes.CDLL(str(resolved)))
    return library, resolved


def _check_hresult(name: str, result: int) -> None:
    if result < 0:
        raise RuntimeError(f"{name} failed with HRESULT 0x{result & 0xFFFFFFFF:08X}")


def _validate_int_key(key: object, *, max_value: int, range_name: str) -> int:
    if isinstance(key, bool) or not isinstance(key, int):
        raise TypeError(f"key must be an int, got {type(key).__name__}")
    if key < 0 or key > max_value:
        raise ValueError(f"key out of {range_name} range: {key}")
    return key


def _try_extract_uint_buffer(
    keys: object,
    *,
    itemsize: Literal[4, 8],
) -> tuple[ctypes.Array[ctypes.c_uint32] | ctypes.Array[ctypes.c_uint64], int] | None:
    if isinstance(keys, (list, tuple, bytes, bytearray, str)):
        return None
    if not isinstance(keys, Buffer):
        return None

    try:
        view = memoryview(keys)
    except TypeError:
        return None

    if view.ndim != 1 or not view.contiguous or view.itemsize != itemsize:
        return None

    valid_formats = (
        ("I", "L", "=I", "<I", "=L", "<L")
        if itemsize == 4
        else ("Q", "L", "=Q", "<Q", "=L", "<L")
    )
    if sys.byteorder != "little" and view.format.startswith("<"):
        return None
    if view.format not in valid_formats:
        return None

    count = len(view)
    if itemsize == 4:
        arr_type_32 = ctypes.c_uint32 * count
        buf_32 = (
            arr_type_32.from_buffer_copy(view)
            if view.readonly
            else arr_type_32.from_buffer(view)
        )
        return buf_32, count

    arr_type_64 = ctypes.c_uint64 * count
    buf_64 = (
        arr_type_64.from_buffer_copy(view)
        if view.readonly
        else arr_type_64.from_buffer(view)
    )
    return buf_64, count


def _coerce_key_array(
    keys: Sequence[int] | Iterable[int] | Buffer,
    *,
    key_size_bytes: Literal[4, 8],
    allow_empty: bool = False,
) -> tuple[
    ctypes.Array[ctypes.c_uint32] | ctypes.Array[ctypes.c_uint64],
    int,
    tuple[int, ...] | None,
]:
    fast_buf = _try_extract_uint_buffer(keys, itemsize=key_size_bytes)
    if fast_buf is not None:
        c_buf, count = fast_buf
        if count == 0 and not allow_empty:
            raise ValueError("keys must not be empty")
        return c_buf, count, None

    if not isinstance(keys, Iterable):
        raise TypeError("keys must be an iterable of ints or a 1D uint buffer")

    max_value = 0xFFFFFFFF if key_size_bytes == 4 else 0xFFFFFFFFFFFFFFFF
    range_name = "uint32" if key_size_bytes == 4 else "uint64"
    validated = [
        _validate_int_key(k, max_value=max_value, range_name=range_name) for k in keys
    ]
    count = len(validated)
    if count == 0 and not allow_empty:
        raise ValueError("keys must not be empty")

    if key_size_bytes == 4:
        packed_32 = array("I", validated)
        c_arr_32 = (ctypes.c_uint32 * count).from_buffer(packed_32)
        return c_arr_32, count, tuple(validated)

    packed_64 = array("Q", validated)
    c_arr_64 = (ctypes.c_uint64 * count).from_buffer(packed_64)
    return c_arr_64, count, tuple(validated)


def _cleanup_jit_handles(
    library: ctypes.CDLL,
    context_value: int | None,
    table_value: int | None,
) -> None:
    if table_value:
        library.PhOnlineJitReleaseTable(_TablePointer(table_value))
    if context_value:
        library.PhOnlineJitClose(_ContextPointer(context_value))


class OnlineJitTable:
    def __init__(
        self,
        *,
        library: ctypes.CDLL,
        context: _ContextPointer,
        table: _TablePointer,
        hash_function: GoodHashFunction,
        key_count: int,
        keys_snapshot: tuple[int, ...] | None,
        key_size_bytes: Literal[4, 8],
        preserve_order: bool,
        effective_backend_id: int,
        effective_vector_width: int,
        library_path: Path,
    ) -> None:
        self._library = library
        self._context = context
        self._table = table
        self._closed = False
        self._key_count = key_count
        self._keys_snapshot = keys_snapshot
        self.key_size_bytes: Literal[4, 8] = key_size_bytes
        self.hash_function = hash_function
        self.preserve_order = preserve_order
        self.effective_backend_id = effective_backend_id
        self.effective_vector_width = effective_vector_width
        self.library_path = library_path
        self._finalizer = weakref.finalize(
            self,
            _cleanup_jit_handles,
            library,
            context.value,
            table.value,
        )

    @property
    def key_count(self) -> int:
        return self._key_count

    @property
    def keys(self) -> Sequence[int]:
        """Captured input keys tuple for iterable inputs, or ``()`` for 1D buffers.

        The zero-copy 1D buffer fast path avoids materializing a Python tuple of
        integers; callers should use :attr:`key_count` for table cardinality.
        """
        return self._keys_snapshot if self._keys_snapshot is not None else ()

    @property
    def table_size_bytes(self) -> int:
        self._ensure_open()
        if hasattr(self._library, "PhOnlineJitGetTableMetrics"):
            metrics = _PhOnlineJitTableMetrics()
            metrics.SizeOfStruct = ctypes.sizeof(_PhOnlineJitTableMetrics)
            result = self._library.PhOnlineJitGetTableMetrics(
                self._table,
                ctypes.byref(metrics),
            )
            _check_hresult("PhOnlineJitGetTableMetrics", result)
            return int(metrics.TableDataSizeInBytes)
        info = _PhOnlineJitTableInfo()
        result = self._library.PhOnlineJitGetTableInfo(
            self._table,
            ctypes.byref(info),
        )
        _check_hresult("PhOnlineJitGetTableInfo", result)
        return int(info.NumberOfTableElements * info.AssignedElementSizeInBytes)

    @property
    def bits_per_key(self) -> float:
        return (self.table_size_bytes * 8.0) / float(self._key_count)

    def _ensure_open(self) -> None:
        if self._closed or not self._table:
            raise RuntimeError("Table is closed")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._finalizer.alive:
            self._finalizer.detach()
        _cleanup_jit_handles(
            self._library,
            self._context.value,
            self._table.value,
        )
        self._table = _TablePointer()
        self._context = _ContextPointer()

    def index(self, key: int) -> int:
        self._ensure_open()
        result_index = ctypes.c_uint32()
        if self.key_size_bytes == 4:
            validated = _validate_int_key(
                key, max_value=0xFFFFFFFF, range_name="uint32"
            )
            result = self._library.PhOnlineJitIndex32(
                self._table,
                ctypes.c_uint32(validated),
                ctypes.byref(result_index),
            )
            _check_hresult("PhOnlineJitIndex32", result)
        else:
            validated = _validate_int_key(
                key, max_value=0xFFFFFFFFFFFFFFFF, range_name="uint64"
            )
            result = self._library.PhOnlineJitIndex64(
                self._table,
                ctypes.c_uint64(validated),
                ctypes.byref(result_index),
            )
            _check_hresult("PhOnlineJitIndex64", result)
        return int(result_index.value)

    def index_into(
        self,
        keys: Sequence[int] | Iterable[int] | Buffer,
        out: Buffer,
    ) -> int:
        self._ensure_open()
        out_view = memoryview(out)
        if out_view.readonly:
            raise ValueError("output buffer must be writable")
        if (
            out_view.ndim != 1
            or not out_view.contiguous
            or out_view.itemsize != 4
            or out_view.format not in ("I", "L", "=I", "<I", "=L", "<L")
        ):
            raise ValueError("output buffer must be a 1D contiguous uint32 buffer")

        c_keys, count, _ = _coerce_key_array(
            keys,
            key_size_bytes=self.key_size_bytes,
            allow_empty=True,
        )
        if len(out_view) < count:
            raise ValueError(
                f"output buffer too small: need {count} elements, got {len(out_view)}"
            )
        if count == 0:
            return 0

        out_buf = (ctypes.c_uint32 * count).from_buffer(out_view, 0)
        self._dispatch_batch(c_keys, count, out_buf)
        return count

    def _dispatch_batch(
        self,
        c_keys: ctypes.Array[ctypes.c_uint32] | ctypes.Array[ctypes.c_uint64],
        count: int,
        out_buf: ctypes.Array[ctypes.c_uint32],
    ) -> None:
        if self.key_size_bytes == 4:
            keys_ptr_32 = ctypes.cast(c_keys, ctypes.POINTER(ctypes.c_uint32))
            if hasattr(self._library, "PhOnlineJitIndex32Batch"):
                result = self._library.PhOnlineJitIndex32Batch(
                    self._table,
                    keys_ptr_32,
                    ctypes.c_size_t(count),
                    out_buf,
                )
                _check_hresult("PhOnlineJitIndex32Batch", result)
                return

            result_index = ctypes.c_uint32()
            for idx in range(count):
                result = self._library.PhOnlineJitIndex32(
                    self._table,
                    keys_ptr_32[idx],
                    ctypes.byref(result_index),
                )
                _check_hresult("PhOnlineJitIndex32", result)
                out_buf[idx] = result_index.value
            return

        keys_ptr_64 = ctypes.cast(c_keys, ctypes.POINTER(ctypes.c_uint64))
        if hasattr(self._library, "PhOnlineJitIndex64Batch"):
            result = self._library.PhOnlineJitIndex64Batch(
                self._table,
                keys_ptr_64,
                ctypes.c_size_t(count),
                out_buf,
            )
            _check_hresult("PhOnlineJitIndex64Batch", result)
            return

        result_index = ctypes.c_uint32()
        for idx in range(count):
            result = self._library.PhOnlineJitIndex64(
                self._table,
                keys_ptr_64[idx],
                ctypes.byref(result_index),
            )
            _check_hresult("PhOnlineJitIndex64", result)
            out_buf[idx] = result_index.value

    def indexes(self, keys: Sequence[int] | Iterable[int] | Buffer) -> list[int]:
        self._ensure_open()
        c_keys, count, _ = _coerce_key_array(
            keys,
            key_size_bytes=self.key_size_bytes,
            allow_empty=True,
        )
        if count == 0:
            return []

        out_array = array("I", [0]) * count
        out_buf = (ctypes.c_uint32 * count).from_buffer(out_array)
        self._dispatch_batch(c_keys, count, out_buf)
        return out_array.tolist()

    def __enter__(self) -> OnlineJitTable:
        return self

    def __exit__(self, *args: object) -> None:
        del args
        self.close()


def build_jit_table(
    keys: Sequence[int] | Iterable[int] | Buffer,
    hash_function: GoodHashFunction = GoodHashFunction.MultiplyShiftR,
    *,
    backend_id: int = PH_ONLINE_JIT_BACKEND_AUTO,
    vector_width: int = 16,
    preserve_order: bool = False,
    keys_are_sorted: bool = False,
    bipartite: bool = False,
    fast_range: bool = False,
    disable_odd_seeds: bool = False,
    compact_pilot: bool = False,
    prefetch: bool = False,
    key_size_bytes: Literal[4, 8] = 4,
    compile_jit: bool = True,
    library_path: str | Path | None = None,
) -> OnlineJitTable:
    if preserve_order and keys_are_sorted:
        raise ValueError("preserve_order and keys_are_sorted are mutually exclusive")
    if compact_pilot and preserve_order:
        raise ValueError(
            "Compact PilotMphf algorithm is non-order-preserving; "
            "set preserve_order=False"
        )
    if compact_pilot and (bipartite or fast_range or disable_odd_seeds):
        raise ValueError(
            "bipartite, fast_range, and disable_odd_seeds flags only apply "
            "to the chm01 algorithm"
        )
    if key_size_bytes not in (4, 8):
        raise ValueError(f"key_size_bytes must be 4 or 8, got {key_size_bytes}")
    if vector_width not in (0, 1, 2, 4, 8, 16):
        raise ValueError(
            f"vector_width must be one of 0, 1, 2, 4, 8, 16; got {vector_width}"
        )

    c_keys, count, keys_snapshot = _coerce_key_array(
        keys,
        key_size_bytes=key_size_bytes,
        allow_empty=False,
    )

    explicit_path = (
        Path(library_path).expanduser() if library_path is not None else None
    )
    prefer_full = backend_id == PH_ONLINE_JIT_BACKEND_LLVM_JIT
    library, resolved_library_path = _load_jit_library(
        explicit_path,
        prefer_full=prefer_full,
    )

    create_flags = 0
    if preserve_order:
        create_flags |= PH_ONLINE_JIT_CREATE_FLAG_PRESERVE_KEY_ORDER
    elif keys_are_sorted:
        create_flags |= PH_ONLINE_JIT_CREATE_FLAG_KEYS_ARE_SORTED
    else:
        create_flags |= PH_ONLINE_JIT_CREATE_FLAG_SORT_KEYS

    if compact_pilot:
        create_flags |= PH_ONLINE_JIT_CREATE_FLAG_COMPACT_PILOT
    elif fast_range:
        create_flags |= (
            PH_ONLINE_JIT_CREATE_FLAG_FASTRANGE
            | PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE
        )
    elif bipartite:
        create_flags |= PH_ONLINE_JIT_CREATE_FLAG_BIPARTITE

    if disable_odd_seeds:
        create_flags |= PH_ONLINE_JIT_CREATE_FLAG_DISABLE_ODD_SEEDS

    compile_flags = PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH if prefetch else 0

    context = _ContextPointer()
    result = library.PhOnlineJitOpen(ctypes.byref(context))
    _check_hresult("PhOnlineJitOpen", result)

    table = _TablePointer()
    effective_backend = ctypes.c_int32(backend_id)
    effective_vector_width = ctypes.c_uint32(1)

    try:
        if key_size_bytes == 4:
            keys_ptr_32 = ctypes.cast(c_keys, ctypes.POINTER(ctypes.c_uint32))
            if hasattr(library, "PhOnlineJitCreateTable32Ex"):
                result = library.PhOnlineJitCreateTable32Ex(
                    context,
                    _JIT_HASH_FUNCTIONS[hash_function],
                    keys_ptr_32,
                    ctypes.c_uint64(count),
                    ctypes.c_uint32(create_flags),
                    ctypes.byref(table),
                )
                _check_hresult("PhOnlineJitCreateTable32Ex", result)
            else:
                if (
                    preserve_order
                    or bipartite
                    or fast_range
                    or disable_odd_seeds
                    or compact_pilot
                ):
                    raise NotImplementedError(
                        "Loaded PerfectHash library does not support "
                        "extended create flags"
                    )
                result = library.PhOnlineJitCreateTable32(
                    context,
                    _JIT_HASH_FUNCTIONS[hash_function],
                    keys_ptr_32,
                    ctypes.c_uint64(count),
                    ctypes.byref(table),
                )
                _check_hresult("PhOnlineJitCreateTable32", result)
        else:
            keys_ptr_64 = ctypes.cast(c_keys, ctypes.POINTER(ctypes.c_uint64))
            if hasattr(library, "PhOnlineJitCreateTable64Ex"):
                result = library.PhOnlineJitCreateTable64Ex(
                    context,
                    _JIT_HASH_FUNCTIONS[hash_function],
                    keys_ptr_64,
                    ctypes.c_uint64(count),
                    ctypes.c_uint32(create_flags),
                    ctypes.byref(table),
                )
                _check_hresult("PhOnlineJitCreateTable64Ex", result)
            else:
                if (
                    preserve_order
                    or bipartite
                    or fast_range
                    or disable_odd_seeds
                    or compact_pilot
                ):
                    raise NotImplementedError(
                        "Loaded PerfectHash library does not support "
                        "extended create flags"
                    )
                result = library.PhOnlineJitCreateTable64(
                    context,
                    _JIT_HASH_FUNCTIONS[hash_function],
                    keys_ptr_64,
                    ctypes.c_uint64(count),
                    ctypes.byref(table),
                )
                _check_hresult("PhOnlineJitCreateTable64", result)

        if compile_jit:
            compile_result = library.PhOnlineJitCompileTableEx(
                context,
                table,
                ctypes.c_int32(backend_id),
                ctypes.c_uint32(vector_width),
                ctypes.c_int32(PH_ONLINE_JIT_MAX_ISA_AUTO),
                ctypes.c_uint32(compile_flags),
                ctypes.byref(effective_backend),
                ctypes.byref(effective_vector_width),
            )
            if backend_id != PH_ONLINE_JIT_BACKEND_AUTO:
                _check_hresult("PhOnlineJitCompileTableEx", compile_result)
            elif compile_result != 0:
                if compile_result not in _EXPECTED_AUTO_COMPILE_FALLBACK_RESULTS:
                    _check_hresult("PhOnlineJitCompileTableEx", compile_result)
                effective_backend = ctypes.c_int32(PH_ONLINE_JIT_BACKEND_AUTO)
                effective_vector_width = ctypes.c_uint32(0)
    except Exception:
        if table:
            library.PhOnlineJitReleaseTable(table)
        if context:
            library.PhOnlineJitClose(context)
        raise

    return OnlineJitTable(
        library=library,
        context=context,
        table=table,
        hash_function=hash_function,
        key_count=count,
        keys_snapshot=keys_snapshot,
        key_size_bytes=key_size_bytes,
        preserve_order=preserve_order,
        effective_backend_id=int(effective_backend.value),
        effective_vector_width=int(effective_vector_width.value),
        library_path=resolved_library_path,
    )
