# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
from unittest.mock import Mock

import pytest

from perfecthash import build_table
from perfecthash.online import find_default_jit_library_path, jit


@pytest.mark.parametrize(
    ("flag_type", "fields"),
    [
        (
            jit._PhOnlineJitCreateFlags,
            "SortKeys PreserveKeyOrder KeysAreSorted NoAssigned16 Bipartite "
            "FastRange CompactPilot DisableOddSeeds CudaSolve Reserved CacheSkew "
            "DisableCacheSkew LargePages DisableLargePages PilotTryLow64 "
            "PilotTryFold PilotAes Unused",
        ),
        (
            jit._PhOnlineJitCompileFlags,
            "StrictVectorWidth PrefetchBatch DeepPrefetchBatch Unused",
        ),
        (
            jit._PhOnlineJitCpuAffinityFlags,
            "HasRecommendation AsymmetricL3 PreferLargeL3 Unused",
        ),
    ],
)
def test_jit_flag_layout(flag_type: type[ctypes.Union], fields: str) -> None:
    assert ctypes.sizeof(flag_type) == ctypes.sizeof(ctypes.c_uint32)
    assert ctypes.alignment(flag_type) == ctypes.alignment(ctypes.c_uint32)
    for bit, name in enumerate(fields.split()):
        flags = flag_type()
        setattr(flags, name, 1)
        assert flags.AsULong == 1 << bit
    flags.AsLong = -1
    assert flags.AsULong == 0xFFFFFFFF


def test_jit_flag_pointers() -> None:
    library = Mock()
    library.PhOnlineJitGetHashAbiVersion.return_value = 4
    jit._bind_jit_library(library)
    for bits in (32, 64, 128):
        create = getattr(library, f"PhOnlineJitCreateTable{bits}Ex")
        assert create.argtypes[4] is ctypes.POINTER(jit._PhOnlineJitCreateFlags)
    assert library.PhOnlineJitCompileTableEx.argtypes[5] is ctypes.POINTER(
        jit._PhOnlineJitCompileFlags
    )
    assert jit._PhOnlineJitTableMetrics.Flags.offset == 20
    assert jit._PhOnlineJitCpuAffinityInfo.Flags.offset == 4


@pytest.mark.skipif(
    find_default_jit_library_path() is None,
    reason="PerfectHash shared library not found for online JIT tests.",
)
@pytest.mark.parametrize("high_guard", [False, True])
def test_wide_guard_with_31_critical_bits(high_guard: bool) -> None:
    # Only a low guard can keep the 32-bit projection nonzero and single-bank.
    prefix = 0xFFFFFFFF00000000 if high_guard else 0xFFFFFFFF00000001
    first_bit = 0 if high_guard else 1
    keys = [prefix, *(prefix | (1 << (i + first_bit)) for i in range(31))]
    with build_table(
        keys, key_size_bytes=8, hash_function="MultiplyShiftRX", fast_range=False
    ) as table:
        assert not table.fast_range
        assert table.bipartite is high_guard
        assert table.lookup_exact_many(keys) == list(range(len(keys)))
