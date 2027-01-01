# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import os
import struct
import sys
import weakref
from array import array
from collections.abc import Buffer, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Literal, cast, overload

from perfecthash.discovery import installed_library_dirs, source_checkout_root
from perfecthash.hash_functions import GoodHashFunction

from ._batch import (
    BatchMode,
    IndexBatch,
    KeyArray,
    Keys,
    Out,
    _coerce_key_array,
    _PhKey128,
    _validate_int_key,
)

_ContextPointer = ctypes.c_void_p
_TablePointer = ctypes.c_void_p

_FAST_RANGE_PRESETS = {"auto": 1, "l1": 2, "l2": 3, "l3": 4}

E_INVALIDARG = 0x80070057 - (1 << 32)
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


class _PhOnlineJitCreateBits(ctypes.Structure):
    _fields_ = [
        ("SortKeys", ctypes.c_uint32, 1),
        ("PreserveKeyOrder", ctypes.c_uint32, 1),
        ("KeysAreSorted", ctypes.c_uint32, 1),
        ("NoAssigned16", ctypes.c_uint32, 1),
        ("Bipartite", ctypes.c_uint32, 1),
        ("FastRange", ctypes.c_uint32, 1),
        ("CompactPilot", ctypes.c_uint32, 1),
        ("DisableOddSeeds", ctypes.c_uint32, 1),
        ("CudaSolve", ctypes.c_uint32, 1),
        ("Reserved", ctypes.c_uint32, 1),
        ("CacheSkew", ctypes.c_uint32, 1),
        ("DisableCacheSkew", ctypes.c_uint32, 1),
        ("LargePages", ctypes.c_uint32, 1),
        ("DisableLargePages", ctypes.c_uint32, 1),
        ("PilotTryLow64", ctypes.c_uint32, 1),
        ("PilotTryFold", ctypes.c_uint32, 1),
        ("PilotAes", ctypes.c_uint32, 1),
        ("Unused", ctypes.c_uint32, 15),
    ]


class _PhOnlineJitCreateFlags(ctypes.Union):
    _anonymous_ = ("Bits",)
    _fields_ = (
        ("AsULong", ctypes.c_uint32),
        ("AsLong", ctypes.c_int32),
        ("Bits", _PhOnlineJitCreateBits),
    )


class _PhOnlineJitCompileBits(ctypes.Structure):
    _fields_ = [
        ("StrictVectorWidth", ctypes.c_uint32, 1),
        ("PrefetchBatch", ctypes.c_uint32, 1),
        ("DeepPrefetchBatch", ctypes.c_uint32, 1),
        ("Unused", ctypes.c_uint32, 29),
    ]


class _PhOnlineJitCompileFlags(ctypes.Union):
    _anonymous_ = ("Bits",)
    _fields_ = (
        ("AsULong", ctypes.c_uint32),
        ("AsLong", ctypes.c_int32),
        ("Bits", _PhOnlineJitCompileBits),
    )


class _PhOnlineJitCpuAffinityBits(ctypes.Structure):
    _fields_ = [
        ("HasRecommendation", ctypes.c_uint32, 1),
        ("AsymmetricL3", ctypes.c_uint32, 1),
        ("PreferLargeL3", ctypes.c_uint32, 1),
        ("Unused", ctypes.c_uint32, 29),
    ]


class _PhOnlineJitCpuAffinityFlags(ctypes.Union):
    _anonymous_ = ("Bits",)
    _fields_ = (
        ("AsULong", ctypes.c_uint32),
        ("AsLong", ctypes.c_int32),
        ("Bits", _PhOnlineJitCpuAffinityBits),
    )


class _PhDownsizePlan128(ctypes.Structure):
    _fields_ = [
        ("Mask", _PhKey128),
        ("Seed", ctypes.c_uint64),
        ("LowBits", ctypes.c_uint32),
        ("OutputBits", ctypes.c_uint32),
    ]


@dataclass(frozen=True, slots=True)
class DownsizePlan128:
    """Native projection used by a 128-bit table, with both mask limbs combined."""

    mask: int
    seed: int
    low_bits: int
    output_bits: int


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
        ("Flags", _PhOnlineJitCreateFlags),
        ("NumberOfKeys", ctypes.c_uint64),
        ("NumberOfTableElements", ctypes.c_uint64),
        ("TableDataSizeInBytes", ctypes.c_uint64),
        ("NumberOfAttempts", ctypes.c_uint64),
        ("NumberOfFailedAttempts", ctypes.c_uint64),
        ("NumberOfSolutionsFound", ctypes.c_uint64),
    ]


class _PhOnlineJitCpuAffinityInfo(ctypes.Structure):
    _fields_ = [
        ("SizeOfStruct", ctypes.c_uint32),
        ("Flags", _PhOnlineJitCpuAffinityFlags),
        ("WorkingSetSizeInBytes", ctypes.c_uint64),
        ("RecommendedGroupMask", ctypes.c_uint64),
        ("RecommendedCpuId", ctypes.c_uint32),
        ("RecommendedProcessorGroup", ctypes.c_uint16),
        ("RecommendedGroupProcessorIndex", ctypes.c_uint8),
        ("Reserved", ctypes.c_uint8),
        ("PermittedCpuCount", ctypes.c_uint32),
        ("RecommendedMatchingCpuCount", ctypes.c_uint32),
        ("L1DataCacheSizeInBytes", ctypes.c_uint32),
        ("L2MaxCoreSizeInBytes", ctypes.c_uint32),
        ("L3MinSliceSizeInBytes", ctypes.c_uint32),
        ("L3MaxSliceSizeInBytes", ctypes.c_uint32),
        ("RecommendedL3SizeInBytes", ctypes.c_uint32),
        ("Reserved2", ctypes.c_uint32),
    ]


class CpuAffinityRecommendation:
    """Read-only cache topology and recommended lookup worker CPU placement.

    Attributes:
        has_recommendation: Whether a permitted logical CPU was identified.
        asymmetric_l3: Whether host CPU groups have unequal L3 slice sizes.
        prefer_large_l3: Whether the working set exceeds per-core L2 on an
            asymmetric-L3 host and therefore prefers the larger 3D V-Cache CCD.
        working_set_bytes: Working set size evaluated in bytes.
        recommended_cpu_id: Flat logical CPU ID, or ``None`` when unavailable.
        recommended_processor_group: Processor group index (0 on single-group
            Windows and Linux <= 64 CPUs).
        recommended_group_processor_index: Bit index (0..63) within the group.
        recommended_group_mask: Bitmask within ``recommended_processor_group``
            of all permitted CPUs sharing the recommended core class and L3
            slice capacity.
        permitted_cpu_count: Number of caller-permitted logical CPUs inspected.
        recommended_matching_cpu_count: Total permitted CPUs matching the
            recommended core class and L3 slice capacity.
        l1_data_cache_bytes: Maximum L1 data cache size per core in bytes.
        l2_max_core_bytes: Maximum L2 cache size per core in bytes.
        l3_min_slice_bytes: Minimum shared L3 slice size in bytes.
        l3_max_slice_bytes: Maximum shared L3 slice size in bytes.
        recommended_l3_bytes: Shared L3 slice size of the recommended CPU.
    """

    __slots__ = (
        "asymmetric_l3",
        "has_recommendation",
        "l1_data_cache_bytes",
        "l2_max_core_bytes",
        "l3_max_slice_bytes",
        "l3_min_slice_bytes",
        "permitted_cpu_count",
        "prefer_large_l3",
        "recommended_cpu_id",
        "recommended_group_mask",
        "recommended_group_processor_index",
        "recommended_l3_bytes",
        "recommended_matching_cpu_count",
        "recommended_processor_group",
        "working_set_bytes",
    )

    def __init__(self, raw: _PhOnlineJitCpuAffinityInfo) -> None:
        self.has_recommendation = bool(raw.Flags.HasRecommendation)
        self.asymmetric_l3 = bool(raw.Flags.AsymmetricL3)
        self.prefer_large_l3 = bool(raw.Flags.PreferLargeL3)
        self.working_set_bytes = int(raw.WorkingSetSizeInBytes)
        self.recommended_cpu_id: int | None = (
            int(raw.RecommendedCpuId) if self.has_recommendation else None
        )
        self.recommended_processor_group = int(raw.RecommendedProcessorGroup)
        self.recommended_group_processor_index = int(raw.RecommendedGroupProcessorIndex)
        self.recommended_group_mask = int(raw.RecommendedGroupMask)
        self.permitted_cpu_count = int(raw.PermittedCpuCount)
        self.recommended_matching_cpu_count = int(raw.RecommendedMatchingCpuCount)
        self.l1_data_cache_bytes = int(raw.L1DataCacheSizeInBytes)
        self.l2_max_core_bytes = int(raw.L2MaxCoreSizeInBytes)
        self.l3_min_slice_bytes = int(raw.L3MinSliceSizeInBytes)
        self.l3_max_slice_bytes = int(raw.L3MaxSliceSizeInBytes)
        self.recommended_l3_bytes = int(raw.RecommendedL3SizeInBytes)

    def __repr__(self) -> str:
        return (
            "CpuAffinityRecommendation("
            f"has_recommendation={self.has_recommendation}, "
            f"asymmetric_l3={self.asymmetric_l3}, "
            f"prefer_large_l3={self.prefer_large_l3}, "
            f"recommended_cpu_id={self.recommended_cpu_id}, "
            f"recommended_l3_bytes={self.recommended_l3_bytes})"
        )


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


PH_ONLINE_JIT_HASH_ABI_VERSION = 4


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
            "Loaded PerfectHash shared library predates hash ABI "
            f"v{PH_ONLINE_JIT_HASH_ABI_VERSION} "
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

    library.PhOnlineJitSetMaxSolveAttempts.argtypes = [_ContextPointer, ctypes.c_uint32]
    library.PhOnlineJitSetMaxSolveAttempts.restype = ctypes.c_int32
    library.PhOnlineJitSetCreateSeeds.argtypes = [
        _ContextPointer,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
    ]
    library.PhOnlineJitSetCreateSeeds.restype = ctypes.c_int32
    library.PhOnlineJitSetCudaSolveOptions.argtypes = [
        _ContextPointer,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    library.PhOnlineJitSetCudaSolveOptions.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitSetFastRangeOptions"):
        library.PhOnlineJitSetFastRangeOptions.argtypes = [
            _ContextPointer,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint32,
        ]
        library.PhOnlineJitSetFastRangeOptions.restype = ctypes.c_int32

    for bits, key_type in (
        (32, ctypes.c_uint32),
        (64, ctypes.c_uint64),
        (128, _PhKey128),
    ):
        create_args = [
            _ContextPointer,
            ctypes.c_int32,
            ctypes.POINTER(key_type),
            ctypes.c_uint64,
        ]
        name = f"PhOnlineJitCreateTable{bits}"
        create = getattr(library, name, None)
        if create is not None:
            create.argtypes = [*create_args, ctypes.POINTER(_TablePointer)]
            create.restype = ctypes.c_int32
        create_ex = getattr(library, name + "Ex", None)
        if create_ex is not None:
            create_ex.argtypes = [
                *create_args,
                ctypes.POINTER(_PhOnlineJitCreateFlags),
                ctypes.POINTER(_TablePointer),
            ]
            create_ex.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitGetDownsizePlan128"):
        library.PhOnlineJitGetDownsizePlan128.argtypes = [
            _TablePointer,
            ctypes.POINTER(_PhDownsizePlan128),
        ]
        library.PhOnlineJitGetDownsizePlan128.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitIndex128"):
        library.PhOnlineJitIndex128.argtypes = [
            _TablePointer,
            _PhKey128,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        library.PhOnlineJitIndex128.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitFind128"):
        library.PhOnlineJitFind128.argtypes = [
            _TablePointer,
            _PhKey128,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        library.PhOnlineJitFind128.restype = ctypes.c_int32

    library.PhOnlineJitCompileTableEx.argtypes = [
        _ContextPointer,
        _TablePointer,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(_PhOnlineJitCompileFlags),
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

    if hasattr(library, "PhOnlineJitQueryRecommendedCpuAffinityForSize"):
        library.PhOnlineJitQueryRecommendedCpuAffinityForSize.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(_PhOnlineJitCpuAffinityInfo),
        ]
        library.PhOnlineJitQueryRecommendedCpuAffinityForSize.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitGetTableRecommendedCpuAffinity"):
        library.PhOnlineJitGetTableRecommendedCpuAffinity.argtypes = [
            _TablePointer,
            ctypes.POINTER(_PhOnlineJitCpuAffinityInfo),
        ]
        library.PhOnlineJitGetTableRecommendedCpuAffinity.restype = ctypes.c_int32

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

    for name, key_type in (
        ("PhOnlineJitIndex32Batch", ctypes.c_uint32),
        ("PhOnlineJitIndex64Batch", ctypes.c_uint64),
        ("PhOnlineJitIndex32BatchPrefetch", ctypes.c_uint32),
        ("PhOnlineJitIndex64BatchPrefetch", ctypes.c_uint64),
        ("PhOnlineJitIndex32BatchStreaming", ctypes.c_uint32),
        ("PhOnlineJitIndex128Batch", _PhKey128),
        ("PhOnlineJitFind128Batch", _PhKey128),
    ):
        batch = getattr(library, name, None)
        if batch is not None:
            batch.argtypes = [
                _TablePointer,
                ctypes.POINTER(key_type),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            batch.restype = ctypes.c_int32

    if hasattr(library, "PhOnlineJitPrepareExactEntries"):
        library.PhOnlineJitPrepareExactEntries.argtypes = [
            _TablePointer,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        library.PhOnlineJitPrepareExactEntries.restype = ctypes.c_int32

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


def _call_optional(library: ctypes.CDLL, name: str, *args: object) -> int:
    function = getattr(library, name, None)
    if function is None:
        raise NotImplementedError(f"Loaded PerfectHash library lacks {name}")
    return int(function(*args))


def _table_metrics(
    library: ctypes.CDLL, table: _TablePointer
) -> _PhOnlineJitTableMetrics | None:
    get_metrics = getattr(library, "PhOnlineJitGetTableMetrics", None)
    if get_metrics is None:
        return None
    metrics = _PhOnlineJitTableMetrics()
    metrics.SizeOfStruct = ctypes.sizeof(metrics)
    _check_hresult(
        "PhOnlineJitGetTableMetrics", get_metrics(table, ctypes.byref(metrics))
    )
    return metrics


def _cleanup_jit_handles(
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
            library.PhOnlineJitReleaseTable(_TablePointer(table_value))
    finally:
        if context_value:
            library.PhOnlineJitClose(_ContextPointer(context_value))


class OnlineJitTable(IndexBatch):
    def __init__(
        self,
        *,
        library: ctypes.CDLL,
        context: _ContextPointer,
        table: _TablePointer,
        hash_function: GoodHashFunction,
        key_count: int,
        keys_snapshot: tuple[int, ...] | None,
        key_size_bytes: Literal[4, 8, 16],
        preserve_order: bool,
        effective_backend_id: int,
        effective_vector_width: int,
        library_path: Path,
        bipartite: bool = False,
        fast_range: bool = False,
    ) -> None:
        self._library = library
        self._context = context
        self._table = table
        self._closed = False
        self._key_count = key_count
        self._keys_snapshot = keys_snapshot
        self._entries: array[int] | None = None
        self._exact128 = False
        self.key_size_bytes: Literal[4, 8, 16] = key_size_bytes
        self.hash_function = hash_function
        self.preserve_order = preserve_order
        self.bipartite = bipartite or fast_range
        self.fast_range = fast_range
        self.effective_backend_id = effective_backend_id
        self.effective_vector_width = effective_vector_width
        self.library_path = library_path
        self._finalizer = weakref.finalize(
            self,
            _cleanup_jit_handles,
            library,
            context,
            table,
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
        metrics = _table_metrics(self._library, self._table)
        if metrics is not None:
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

    def recommended_cpu_affinity(self) -> CpuAffinityRecommendation:
        self._ensure_open()
        if not hasattr(self._library, "PhOnlineJitGetTableRecommendedCpuAffinity"):
            raise NotImplementedError(
                "Loaded PerfectHash library does not support CPU affinity queries"
            )
        raw = _PhOnlineJitCpuAffinityInfo()
        raw.SizeOfStruct = ctypes.sizeof(_PhOnlineJitCpuAffinityInfo)
        result = self._library.PhOnlineJitGetTableRecommendedCpuAffinity(
            self._table,
            ctypes.byref(raw),
        )
        _check_hresult("PhOnlineJitGetTableRecommendedCpuAffinity", result)
        return CpuAffinityRecommendation(raw)

    def _ensure_open(self) -> None:
        if self._closed or not self._table:
            raise RuntimeError("Table is closed")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._finalizer()
        self._entries = None

    def index(self, key: int) -> int:
        self._ensure_open()
        result_index = ctypes.c_uint32()
        if self.key_size_bytes == 16:
            index128 = getattr(self._library, "PhOnlineJitIndex128", None)
            if index128 is None:
                return self.index_many([key])[0]
            validated = _validate_int_key(
                key, max_value=(1 << 128) - 1, range_name="uint128"
            )
            pair = _PhKey128(validated & 0xFFFFFFFFFFFFFFFF, validated >> 64)
            result = index128(self._table, pair, ctypes.byref(result_index))
            _check_hresult("PhOnlineJitIndex128", result)
        elif self.key_size_bytes == 4:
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

    def find128(self, key: int) -> int:
        """Return a verified slot or 0xFFFFFFFF on a 128-bit table."""
        self._ensure_open()
        if self.key_size_bytes != 16:
            raise ValueError("find128 requires a 128-bit table")
        if not self._exact128:
            raise NotImplementedError("find128 requires exact=True")
        key = _validate_int_key(key, max_value=(1 << 128) - 1, range_name="uint128")
        pair = _PhKey128(key & 0xFFFFFFFFFFFFFFFF, key >> 64)
        slot = ctypes.c_uint32()
        name = "PhOnlineJitFind128"
        status = _call_optional(
            self._library, name, self._table, pair, ctypes.byref(slot)
        )
        _check_hresult(name, status)
        return slot.value

    def get_downsize_plan128(self) -> DownsizePlan128 | None:
        """Return the successful projection, or None for direct 128-bit AES."""
        self._ensure_open()
        if self.key_size_bytes != 16:
            raise ValueError("get_downsize_plan128 requires a 128-bit table")
        plan = _PhDownsizePlan128()
        name = "PhOnlineJitGetDownsizePlan128"
        status = _call_optional(self._library, name, self._table, ctypes.byref(plan))
        if status == PH_E_NOT_IMPLEMENTED:
            return None
        _check_hresult(name, status)
        return DownsizePlan128(
            mask=plan.Mask.Low | (plan.Mask.High << 64),
            seed=plan.Seed,
            low_bits=plan.LowBits,
            output_bits=plan.OutputBits,
        )

    def _prepare_exact(self, keys: KeyArray) -> None:
        width = self.key_size_bytes
        if width == 16:
            # Wide tables own the original keys in slot order.
            self._exact128 = True
            return
        name = f"PhOnlineJitLookupExact{8 * width}"
        lookup = getattr(self._library, name, None)
        if lookup is None:
            return
        # A zero-length probe checks support for this table and key width
        # before reserving verification storage.
        status = lookup(self._table, None, 0, None, None)
        if status == PH_E_NOT_IMPLEMENTED:
            return
        _check_hresult(name, status)
        # Packed (key, slot) entries also select the compiled CompactPilot
        # producer for exact lookups. A 64-bit entry ends in a reserved word.
        count = self.key_count
        entries = array("I" if width == 4 else "Q", [0, 0]) * count
        prepare = getattr(self._library, "PhOnlineJitPrepareExactEntries", None)
        if prepare is not None:
            result = prepare(self._table, keys, count, width, entries.buffer_info()[0])
            _check_hresult("PhOnlineJitPrepareExactEntries", result)
        else:
            # For builds without the packing helper, only construction
            # needs the scatter. Lookups still make one native call.
            slots = (ctypes.c_uint32 * count)()
            self._dispatch_batch(keys, count, slots, "index")
            ctypes.memset(entries.buffer_info()[0], 0xFF, count * width * 2)
            for key, slot in zip(keys, slots, strict=True):
                row_offset = (slot * 2 + 1) * width
                if (
                    slot >= count
                    or struct.unpack_from("=I", entries, row_offset)[0] != 0xFFFFFFFF
                ):
                    _check_hresult("PhOnlineJitPrepareExactEntries", E_INVALIDARG)
                if width == 4:
                    struct.pack_into("=II", entries, slot * 8, key, slot)
                else:
                    struct.pack_into("=QII", entries, slot * 16, key, slot, 0)
        self._entries = entries

    @overload
    def lookup_exact_many(self, keys: Keys, *, out: None = None) -> list[int]: ...

    @overload
    def lookup_exact_many(self, keys: Keys, *, out: Out) -> Out: ...

    def lookup_exact_many(
        self, keys: Keys, *, out: Buffer | None = None
    ) -> list[int] | Buffer:
        """Return verified slots, using 0xFFFFFFFF for each nonmember."""
        if self._entries is None and not self._exact128:
            self._ensure_open()
            raise NotImplementedError(
                "Exact lookup requires a compatible library and exact=True"
            )
        return self._batch(keys, out, mode="exact")[0]

    @overload
    def index_batch_streaming(self, keys: Keys, *, out: None = None) -> list[int]: ...

    @overload
    def index_batch_streaming(self, keys: Keys, *, out: Out) -> Out: ...

    def index_batch_streaming(
        self, keys: Keys, *, out: Buffer | None = None
    ) -> list[int] | Buffer:
        """Index known members using asymmetric FastRange Bank 2 prefetch."""
        self._ensure_open()
        if self.key_size_bytes != 4:
            raise ValueError("index_batch_streaming requires 32-bit keys")
        return self._batch(keys, out, mode="streaming")[0]

    def _dispatch_batch(
        self,
        keys: KeyArray,
        count: int,
        out: ctypes.Array[ctypes.c_uint32],
        mode: BatchMode,
    ) -> None:
        bits = 8 * self.key_size_bytes
        if mode == "streaming":
            name = "PhOnlineJitIndex32BatchStreaming"
            status = _call_optional(self._library, name, self._table, keys, count, out)
            if status == PH_E_NOT_IMPLEMENTED:
                raise NotImplementedError("Stream64 requires asymmetric FastRange CHM")
            _check_hresult(name, status)
            return
        if bits == 128:
            name = (
                "PhOnlineJitFind128Batch"
                if mode == "exact"
                else "PhOnlineJitIndex128Batch"
            )
            _check_hresult(
                name, _call_optional(self._library, name, self._table, keys, count, out)
            )
            return
        if mode == "exact":
            entries = self._entries
            assert entries is not None
            verify = _PhOnlineJitVerify(
                SizeOfStruct=ctypes.sizeof(_PhOnlineJitVerify),
                NumberOfSlots=self.key_count,
                Entries=entries.buffer_info()[0],
            )
            name = f"PhOnlineJitLookupExact{bits}"
            lookup = getattr(self._library, name)
            _check_hresult(
                name, lookup(self._table, keys, count, ctypes.byref(verify), out)
            )
            return

        name = f"PhOnlineJitIndex{bits}Batch"
        batch = getattr(self._library, name, None)
        if batch is not None:
            _check_hresult(name, batch(self._table, keys, count, out))
        else:
            for idx, key in enumerate(keys):
                out[idx] = self.index(key)

    def __enter__(self) -> OnlineJitTable:
        return self

    def __exit__(self, *args: object) -> None:
        del args
        self.close()


def _resolve_fast_range(
    fast_range: bool | None,
    *,
    compact_pilot: bool,
    llvm_jit: bool,
    bipartite: bool,
    custom_sizing: bool,
) -> bool:
    """Apply CHM defaults without overriding an explicit layout choice."""
    if custom_sizing:
        if fast_range is False:
            raise ValueError(
                "Bank ratios, asymmetry_preset and cache_skew require fast_range=True"
            )
        fast_range = True
    if compact_pilot and (bipartite or fast_range):
        raise ValueError("bipartite and fast_range only apply to the chm01 algorithm")
    if llvm_jit and (compact_pilot or bipartite or fast_range):
        raise ValueError("llvm_jit supports only Classic Pow2 chm01 tables")
    if fast_range is None:
        return not (compact_pilot or llvm_jit or bipartite)
    return fast_range


def build_jit_table(
    keys: Sequence[int] | Iterable[int] | Buffer,
    hash_function: GoodHashFunction = GoodHashFunction.XorShiftMultiplyRX,
    *,
    backend_id: int = PH_ONLINE_JIT_BACKEND_AUTO,
    vector_width: int = 16,
    preserve_order: bool = False,
    keys_are_sorted: bool = False,
    bipartite: bool = False,
    fast_range: bool | None = None,
    bank1_ratio: float | None = None,
    bank2_ratio: float | None = None,
    asymmetry_preset: str | None = None,
    cache_skew: bool | None = None,
    max_solve_attempts: int | None = None,
    disable_odd_seeds: bool = False,
    compact_pilot: bool = False,
    pilot_aes: bool = False,
    pilot_try_low64: bool = False,
    pilot_try_fold: bool = False,
    large_pages: bool | None = None,
    prefetch: bool = False,
    deep_prefetch_batch: bool = True,
    exact: bool = True,
    key_size_bytes: Literal[4, 8, 16] = 4,
    compile_jit: bool = True,
    library_path: str | Path | None = None,
) -> OnlineJitTable:
    """Build a CHM or compact pilot table.

    CHM defaults to XorShiftMultiplyRX and FastRange. Use fast_range=False
    to request Classic Pow2 or bipartite=True for Bipartite Pow2. Wide
    key projections may require separate banks even with fast_range=False.
    CompactPilot and the LLVM JIT automatically omit FastRange. Legacy constructors
    without extended flags also omit FastRange unless explicitly requested,
    in which case construction raises NotImplementedError.
    Either bank ratio (elements per key) or a preset selects FastRange.
    The solver derives a missing ratio. Set cache_skew to override automatic
    skew for custom sizing or a first FastRange bank larger than 32 KiB.
    max_solve_attempts caps the first-winner CHM search (default 4096).
    With compact_pilot=True, pilot_aes selects CPU-only AES hashing.
    """
    if pilot_aes and not compact_pilot:
        raise ValueError("pilot_aes requires CompactPilot (pilot_mphf)")
    if pilot_try_low64 or pilot_try_fold:
        if not compact_pilot or key_size_bytes != 16:
            raise ValueError(
                "pilot_try_low64 and pilot_try_fold require 128-bit CompactPilot"
            )
        if pilot_aes or (pilot_try_low64 and pilot_try_fold):
            raise ValueError(
                "pilot_try_low64, pilot_try_fold and pilot_aes are mutually exclusive"
            )
    if key_size_bytes == 16:
        if compact_pilot and large_pages is not None:
            raise ValueError("128-bit CompactPilot requires large_pages=None")
        if backend_id == PH_ONLINE_JIT_BACKEND_LLVM_JIT and compile_jit:
            raise ValueError("128-bit tables do not support LLVM JIT")
    if max_solve_attempts is not None:
        if (
            not isinstance(max_solve_attempts, int)
            or isinstance(max_solve_attempts, bool)
            or not 1 <= max_solve_attempts <= 0xFFFFFFFF
        ):
            raise ValueError("max_solve_attempts must be a positive 32-bit integer")
        if compact_pilot:
            raise ValueError("max_solve_attempts only applies to chm01")

    preset = 0
    if asymmetry_preset is not None:
        if bank1_ratio is not None or bank2_ratio is not None:
            raise ValueError("asymmetry_preset and bank ratios are mutually exclusive")
        preset = _FAST_RANGE_PRESETS.get(asymmetry_preset.lower(), 0)
        if not preset:
            raise ValueError("asymmetry_preset must be Auto, L1, L2 or L3")
    for ratio in (bank1_ratio, bank2_ratio):
        if ratio is not None and not 0 < ratio <= 0xFFFFFFFF:
            raise ValueError("bank ratios must be positive and at most 4294967295")
    custom_banks = preset != 0 or bank1_ratio is not None or bank2_ratio is not None
    custom_sizing = custom_banks or cache_skew is not None
    use_fast_range = _resolve_fast_range(
        fast_range,
        compact_pilot=compact_pilot,
        llvm_jit=backend_id == PH_ONLINE_JIT_BACKEND_LLVM_JIT,
        bipartite=bipartite,
        custom_sizing=custom_sizing,
    )
    if preserve_order and keys_are_sorted:
        raise ValueError("preserve_order and keys_are_sorted are mutually exclusive")
    if compact_pilot and preserve_order:
        raise ValueError(
            "Compact PilotMphf algorithm is non-order-preserving; "
            "set preserve_order=False"
        )
    if compact_pilot and disable_odd_seeds:
        raise ValueError("disable_odd_seeds only applies to the chm01 algorithm")
    if key_size_bytes not in (4, 8, 16):
        raise ValueError(f"key_size_bytes must be 4, 8 or 16, got {key_size_bytes}")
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

    name = f"PhOnlineJitCreateTable{8 * key_size_bytes}"
    create_ex = getattr(library, name + "Ex", None)
    if create_ex is None and fast_range is None and not custom_sizing:
        use_fast_range = False

    if custom_sizing and not hasattr(library, "PhOnlineJitSetFastRangeOptions"):
        raise NotImplementedError(
            "Loaded PerfectHash library does not support FastRange sizing options"
        )

    create_flags = _PhOnlineJitCreateFlags()
    if preserve_order:
        create_flags.PreserveKeyOrder = 1
    elif keys_are_sorted:
        create_flags.KeysAreSorted = 1
    else:
        create_flags.SortKeys = 1

    if compact_pilot:
        create_flags.CompactPilot = 1
        create_flags.PilotAes = bool(pilot_aes)
        create_flags.PilotTryLow64 = bool(pilot_try_low64)
        create_flags.PilotTryFold = bool(pilot_try_fold)
    elif use_fast_range:
        create_flags.FastRange = 1
        create_flags.Bipartite = 1
    elif bipartite:
        create_flags.Bipartite = 1

    if cache_skew is not None:
        create_flags.CacheSkew = bool(cache_skew)
        create_flags.DisableCacheSkew = not cache_skew
    if large_pages is not None:
        create_flags.LargePages = bool(large_pages)
        create_flags.DisableLargePages = not large_pages
    create_flags.DisableOddSeeds = bool(disable_odd_seeds)

    compile_flags = _PhOnlineJitCompileFlags()
    compile_flags.PrefetchBatch = bool(prefetch)
    if compact_pilot and deep_prefetch_batch and vector_width in (0, 16):
        compile_flags.DeepPrefetchBatch = 1

    context = _ContextPointer()
    table = _TablePointer()
    effective_backend = ctypes.c_int32(backend_id)
    effective_vector_width = ctypes.c_uint32(1)

    try:
        result = library.PhOnlineJitOpen(ctypes.byref(context))
        _check_hresult("PhOnlineJitOpen", result)

        if max_solve_attempts is not None:
            result = library.PhOnlineJitSetMaxSolveAttempts(context, max_solve_attempts)
            _check_hresult("PhOnlineJitSetMaxSolveAttempts", result)

        if custom_banks:
            result = library.PhOnlineJitSetFastRangeOptions(
                context, bank1_ratio or 0.0, bank2_ratio or 0.0, preset
            )
            _check_hresult("PhOnlineJitSetFastRangeOptions", result)

        args = (
            context,
            _JIT_HASH_FUNCTIONS[hash_function],
            c_keys,
            ctypes.c_uint64(count),
        )
        if create_ex is not None:
            name += "Ex"
            result = create_ex(*args, ctypes.byref(create_flags), ctypes.byref(table))
        elif (
            create_flags.SortKeys or create_flags.KeysAreSorted
        ) and create_flags.AsULong.bit_count() == 1:
            # Legacy constructors sort unconditionally. Only narrow buffers
            # lack an integer snapshot.
            if keys_are_sorted:
                values = keys_snapshot or cast(Iterable[int], c_keys)
                if any(a >= b for a, b in pairwise(values)):
                    raise ValueError("keys_are_sorted requires strictly ascending keys")
            result = _call_optional(library, name, *args, ctypes.byref(table))
        else:
            raise NotImplementedError(
                f"Loaded PerfectHash library lacks {name}Ex for extended create flags"
            )
        _check_hresult(name, result)

        if compile_jit:

            def compile_table() -> int:
                return int(
                    library.PhOnlineJitCompileTableEx(
                        context,
                        table,
                        ctypes.c_int32(backend_id),
                        ctypes.c_uint32(vector_width),
                        ctypes.c_int32(PH_ONLINE_JIT_MAX_ISA_AUTO),
                        ctypes.byref(compile_flags),
                        ctypes.byref(effective_backend),
                        ctypes.byref(effective_vector_width),
                    )
                )

            compile_result = compile_table()
            # CPUs without D32 may still support ordinary RawDog.
            if (
                compile_flags.DeepPrefetchBatch
                and compile_result < 0
                and (
                    backend_id == PH_ONLINE_JIT_BACKEND_AUTO
                    or compile_result in (E_INVALIDARG, PH_E_NOT_IMPLEMENTED)
                )
            ):
                compile_flags.DeepPrefetchBatch = 0
                compile_result = compile_table()
            if backend_id != PH_ONLINE_JIT_BACKEND_AUTO:
                _check_hresult("PhOnlineJitCompileTableEx", compile_result)
            elif compile_result != 0:
                if compile_result not in _EXPECTED_AUTO_COMPILE_FALLBACK_RESULTS:
                    _check_hresult("PhOnlineJitCompileTableEx", compile_result)
                effective_backend = ctypes.c_int32(PH_ONLINE_JIT_BACKEND_AUTO)
                effective_vector_width = ctypes.c_uint32(0)

        # A 64-bit projection can require separate banks even when the
        # caller requests Classic Pow2. Older libraries lack layout metrics.
        if key_size_bytes == 8 and not (compact_pilot or use_fast_range or bipartite):
            metrics = _table_metrics(library, table)
            if metrics is not None:
                bipartite = bool(metrics.Flags.Bipartite)

        online = OnlineJitTable(
            library=library,
            context=context,
            table=table,
            hash_function=hash_function,
            key_count=count,
            keys_snapshot=keys_snapshot,
            key_size_bytes=key_size_bytes,
            preserve_order=preserve_order,
            # The native 128-bit CHM projection always uses separate banks.
            bipartite=bipartite or (key_size_bytes == 16 and not compact_pilot),
            fast_range=use_fast_range,
            effective_backend_id=int(effective_backend.value),
            effective_vector_width=int(effective_vector_width.value),
            library_path=resolved_library_path,
        )
        if exact:
            online._prepare_exact(c_keys)
        return online
    except BaseException:
        _cleanup_jit_handles(library, context, table)
        raise


def query_recommended_cpu_affinity(
    working_set_bytes: int,
    *,
    library_path: Path | str | None = None,
) -> CpuAffinityRecommendation:
    """Query read-only cache topology and recommended lookup worker CPU affinity.

    Never modifies process or thread affinity. On dual-CCD AMD 3D V-Cache
    hosts, working sets up to ``l2_max_core_bytes`` recommend the higher-clocked
    Frequency CCD and larger working sets recommend the larger 3D V-Cache CCD.
    """
    if working_set_bytes < 0 or working_set_bytes > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("working_set_bytes must fit in uint64")
    explicit_path = (
        Path(library_path).expanduser() if library_path is not None else None
    )
    library, _ = _load_jit_library(explicit_path)
    if not hasattr(library, "PhOnlineJitQueryRecommendedCpuAffinityForSize"):
        raise NotImplementedError(
            "Loaded PerfectHash library does not support CPU affinity queries"
        )
    raw = _PhOnlineJitCpuAffinityInfo()
    raw.SizeOfStruct = ctypes.sizeof(_PhOnlineJitCpuAffinityInfo)
    result = library.PhOnlineJitQueryRecommendedCpuAffinityForSize(
        ctypes.c_uint64(working_set_bytes),
        ctypes.byref(raw),
    )
    _check_hresult("PhOnlineJitQueryRecommendedCpuAffinityForSize", result)
    return CpuAffinityRecommendation(raw)
