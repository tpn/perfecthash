# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import os
from array import array
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import pytest

from perfecthash import (
    BuildTableOptions,
    DownsizePlan128,
    TableAlgorithm,
    TableBackend,
    build_table,
)
from perfecthash.hash_functions import GOOD_HASH_FUNCTIONS, GoodHashFunction
from perfecthash.online import jit
from perfecthash.online.rawdog_jit import find_default_rawdog_jit_library_path

pytestmark = pytest.mark.skipif(
    find_default_rawdog_jit_library_path() is None,
    reason="PerfectHash shared library not found for Table API tests.",
)


@pytest.fixture(scope="module")
def expected_backend() -> TableBackend:
    profile = os.environ.get("PERFECTHASH_BUILD_PROFILE")
    if profile == "online-llvm-jit":
        return TableBackend.LlvmJit
    if not profile:
        # A standalone pytest invocation may point at an installed SDK.
        # Probe explicit RawDog support independently of auto-selection.
        try:
            with build_table(
                [1, 3, 5, 7, 11, 13, 17, 19],
                hash_function="MultiplyShiftR",
                backend=TableBackend.RawdogJit,
            ) as table:
                assert table.backend == TableBackend.RawdogJit
        except RuntimeError as exc:
            if str(exc) != "PhOnlineJitCompileTableEx failed with HRESULT 0xE0040230":
                raise
            return TableBackend.LlvmJit
    return TableBackend.RawdogJit


@pytest.mark.parametrize("width", [4, 8, 16])
def test_build_table_layout_defaults(width: Literal[4, 8, 16]) -> None:
    defaults = BuildTableOptions(key_size_bytes=width)
    assert defaults.hash_function == GoodHashFunction.XorShiftMultiplyRX
    assert defaults.fast_range
    keys = [i << (8 * width - 32) for i in range(33)]
    with build_table(keys, key_size_bytes=width) as table:
        assert table.hash_function == defaults.hash_function
        assert table.fast_range and table.bipartite
        probes = [0, keys[-1], keys[-1] + 1]
        assert table.lookup_exact_many(probes) == [0, 32, 0xFFFFFFFF]


def test_build_table_layout_overrides() -> None:
    keys = range(33)
    banks = BuildTableOptions(bipartite=True)
    assert not banks.fast_range
    with build_table(keys, **banks.model_dump()) as table:
        assert table.bipartite and not table.fast_range
        assert table.index(0) == 0

    with build_table(keys[1:], fast_range=False) as table:
        assert not table.fast_range and not table.bipartite
        assert table.hash_function == GoodHashFunction.XorShiftMultiplyRX
        assert table.index_many(keys[1:]) == list(range(32))

    assert not BuildTableOptions(backend=TableBackend.LlvmJit).fast_range
    assert not BuildTableOptions(algorithm=TableAlgorithm.PilotMphf).fast_range
    with build_table(keys, algorithm="CompactPilot") as table:
        assert not table.fast_range and not table.bipartite
        assert sorted(table.index_many(keys)) == list(keys)


def test_jit_layout_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    library, path = jit._load_jit_library()
    monkeypatch.setattr(jit, "_load_jit_library", Mock(return_value=(library, path)))
    create = Mock(wraps=library.PhOnlineJitCreateTable32Ex)
    monkeypatch.setattr(library, "PhOnlineJitCreateTable32Ex", create)
    keys = range(1, 34)
    sort = 1 << 0
    banks = 1 << 4

    def create_word() -> int:
        flags = create.call_args.args[4]._obj
        assert isinstance(flags, jit._PhOnlineJitCreateFlags)
        return int(flags.AsULong)

    with jit.build_jit_table(keys, compile_jit=False) as table:
        assert table.fast_range and table.bipartite
        assert table.hash_function == GoodHashFunction.XorShiftMultiplyRX
        assert create.call_args.args[1] == jit._JIT_HASH_FUNCTIONS[table.hash_function]
        expected = sort | banks | (1 << 5)
        assert create_word() == expected
    with jit.build_jit_table(keys, fast_range=False, compile_jit=False):
        assert create_word() == sort
    with jit.build_jit_table(keys, bipartite=True, compile_jit=False):
        assert create_word() == sort | banks
    with jit.build_jit_table(keys, compact_pilot=True, compile_jit=False):
        expected = sort | (1 << 6)
        assert create_word() == expected
    with jit.build_jit_table(
        keys, backend_id=jit.PH_ONLINE_JIT_BACKEND_LLVM_JIT, compile_jit=False
    ):
        assert create_word() == sort


def test_incompatible_layouts() -> None:
    keys = range(1, 34)
    with pytest.raises(ValueError, match=r"llvm_jit.*Classic Pow2"):
        build_table(keys, backend="llvm_jit", fast_range=True)
    with pytest.raises(ValueError, match=r"llvm_jit.*Classic Pow2"):
        build_table(keys, backend="llvm_jit", bipartite=True)
    with pytest.raises(ValueError, match=r"llvm_jit.*Classic Pow2"):
        build_table(keys, backend="llvm_jit", algorithm="pilot")
    with pytest.raises(ValueError, match=r"llvm_jit.*Classic Pow2"):
        jit.build_jit_table(
            keys, backend_id=jit.PH_ONLINE_JIT_BACKEND_LLVM_JIT, fast_range=True
        )
    with pytest.raises(ValueError, match="chm01"):
        build_table(keys, algorithm="pilot", bipartite=True)
    with pytest.raises(ValueError, match="chm01"):
        jit.build_jit_table(keys, compact_pilot=True, fast_range=True)
    with pytest.raises(ValueError, match="require fast_range"):
        BuildTableOptions(fast_range=False, bank1_ratio=0.5)
    with pytest.raises(ValueError, match="require fast_range"):
        build_table(keys, fast_range=False, asymmetry_preset="L1")
    with pytest.raises(ValueError, match="require fast_range"):
        jit.build_jit_table(keys, fast_range=False, cache_skew=False)


def test_build_table_auto_selects_backend(expected_backend: TableBackend) -> None:
    keys = [1, 3, 5, 7, 11, 13, 17, 19]

    with build_table(
        keys,
        hash_function="MultiplyShiftR",
        fast_range=False,  # Classic Pow2 is available on both JIT backends.
    ) as table:
        indexes = table.index_many(keys)

    assert table.backend == expected_backend
    assert table.hash_function == GoodHashFunction.MultiplyShiftR
    assert table.key_count == len(keys)
    assert table.vector_width >= 1
    assert len(indexes) == len(set(indexes))


def test_build_table_accepts_explicit_options_model(
    expected_backend: TableBackend,
) -> None:
    keys = [37, 13, 1, 53, 7, 19, 41, 3]
    options = BuildTableOptions(
        hash_function=GoodHashFunction.MultiplyShiftR,
        backend=expected_backend,
    )

    with build_table(
        keys,
        hash_function=options.hash_function,
        backend=options.backend,
        library_path=options.library_path,
    ) as table:
        assert table.backend == expected_backend
        assert len(set(table.index_many(keys))) == len(keys)

    if expected_backend == TableBackend.LlvmJit:
        with pytest.raises(
            RuntimeError, match=r"PhOnlineJitCompileTableEx.*0xE0040230"
        ):
            build_table(keys, backend=TableBackend.RawdogJit)


def test_build_table_preserve_order_runtime_option() -> None:
    keys = [
        9001,
        42,
        777,
        3,
        65531,
        19,
        1025,
        88,
        513,
        7,
        12345,
        29,
        4099,
        61,
        17,
        99,
        5,
    ]

    with build_table(keys, preserve_order=True) as ordered_table:
        assert ordered_table.preserve_order is True
        assert ordered_table.index_many(keys) == list(range(len(keys)))
        for idx, key in enumerate(keys):
            assert ordered_table.index(key) == idx

    with build_table(keys, preserve_order=False) as sorted_table:
        assert sorted_table.preserve_order is False
        sorted_keys = sorted(keys)
        indexes = sorted_table.index_many(sorted_keys)
        assert len(indexes) == len(set(indexes))


def test_build_table_buffer_protocol_and_index_into() -> None:
    key_buf = array(
        "I",
        [101, 7, 4099, 33, 8191, 55, 23, 911, 17, 65521, 5, 89, 3, 47, 19, 71, 13],
    )
    out_buf = array("I", [0]) * len(key_buf)

    with build_table(memoryview(key_buf), preserve_order=True) as table:
        written = table.index_into(memoryview(key_buf), out_buf)
        assert written == len(key_buf)
        assert out_buf.tolist() == list(range(len(key_buf)))
        assert table.index_many(key_buf) == list(range(len(key_buf)))


def test_build_table_64bit_downsized_preserve_order() -> None:
    keys = [(1 << 42) | ((25 - i) << 17) for i in range(25)]

    with build_table(
        keys,
        hash_function=GoodHashFunction.MultiplyShiftRX,
        preserve_order=True,
        key_size_bytes=8,
    ) as table:
        assert table.index_many(keys) == list(range(len(keys)))
        for idx, key in enumerate(keys):
            assert table.index(key) == idx


def test_classic_rejects_zero_key_and_bool_and_closed_use() -> None:
    with pytest.raises(RuntimeError, match="0xE004038F"):
        build_table([0, 1, 2, 3, 4, 5, 6, 7], fast_range=False)

    with pytest.raises(TypeError, match="int"):
        build_table([True, 2, 3])

    table = build_table([1, 3, 5, 7])
    table.close()
    with pytest.raises(RuntimeError, match="closed"):
        table.index(1)


@pytest.mark.parametrize("hash_fn", GOOD_HASH_FUNCTIONS)
@pytest.mark.parametrize("fast_range", [False, True])
def test_build_table_bipartite_and_fast_range_support_zero_key_all_good_hashes(
    hash_fn: GoodHashFunction,
    fast_range: bool,
) -> None:
    keys = [0] + [((i * 2654435761) ^ 0x5A5A5A5A) & 0xFFFFFFFF for i in range(1, 65)]

    with build_table(
        keys,
        hash_function=hash_fn,
        preserve_order=True,
        bipartite=not fast_range,
        fast_range=fast_range,
    ) as ordered_table:
        assert ordered_table.bipartite is True
        assert ordered_table.fast_range is fast_range
        assert ordered_table.index(0) == 0
        assert ordered_table.index_many(keys) == list(range(len(keys)))

    with build_table(
        keys,
        hash_function=hash_fn,
        preserve_order=False,
        bipartite=True,
        fast_range=fast_range,
    ) as unordered_table:
        indexes = unordered_table.index_many(keys)
        assert len(indexes) == len(set(indexes))
        if fast_range:
            assert set(indexes) == set(range(len(keys)))


def test_build_table_fast_range_options(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from perfecthash.cli import app

    # With 32-bit assignments, bank 2 gets 1.10 / 0.50 elements per key
    # and skew rounds bank 1 up to 33 cache lines into a 4 KiB page.
    keys = array("I", (i * 2654435761 & 0xFFFFFFFF for i in range(80_000)))
    with build_table(keys, bank1_ratio=0.5, preserve_order=True) as table:
        assert table.fast_range and table.bipartite
        assert table.table_size_bytes == 4 * (40_464 + 176_000)
        assert table.index_many(keys) == list(range(len(keys)))

    # Plain fast_range=True also skews both banks automatically above 32 KiB
    # (placing Bank 2 at byte offset 2,112 mod 4,096) unless cache_skew=False opts out.
    with build_table(keys, fast_range=True) as skewed_fr:
        assert skewed_fr.table_size_bytes == 4 * (84_496 + 84_496)
        aff = skewed_fr.recommended_cpu_affinity()
        assert aff.working_set_bytes == skewed_fr.table_size_bytes
    with build_table(keys, fast_range=True, cache_skew=False) as unskewed_fr:
        assert unskewed_fr.table_size_bytes == 4 * (84_016 + 84_016)

    with build_table(keys, asymmetry_preset="l3", cache_skew=False) as table:
        assert table.table_size_bytes == 4 * (35_200 + 200_000)
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_table(keys, asymmetry_preset="Auto", bank2_ratio=2.5)
    with pytest.raises(ValueError, match="chm01"):
        build_table(keys, algorithm="pilot", cache_skew=False)

    path = tmp_path / "online.keys"
    path.write_bytes(keys.tobytes())
    args = ["build-online", str(path), "--bank1-ratio", "0.5", "--bank2-ratio", "2.5"]
    result = CliRunner().invoke(app, [*args, "--no-cache-skew"])
    assert result.exit_code == 0, result.output
    assert "algorithm=chm01 keys=80000 bytes=960000 " in result.output


def test_build_table_fast_range_boundary_32769_and_64bit_zero_key() -> None:
    keys32 = array(
        "I",
        [0] + [((i * 2654435761) ^ 0x13579BDF) & 0xFFFFFFFF for i in range(1, 32769)],
    )
    for hf in (GoodHashFunction.Mulshrolate4RX, GoodHashFunction.XorShiftMultiplyRX):
        out32 = array("I", [0xFFFFFFFF]) * len(keys32)
        options = BuildTableOptions(
            hash_function=hf,
            bipartite=True,
            fast_range=True,
        )
        assert options.bipartite is True
        assert options.fast_range is True

        with build_table(
            memoryview(keys32),
            hash_function=options.hash_function,
            preserve_order=True,
            fast_range=True,
        ) as table32:
            assert table32.bipartite is True
            assert table32.fast_range is True
            assert table32.index_into(memoryview(keys32), out32) == 32769
            assert out32[0] == 0
            assert out32[32768] == 32768
            assert out32.tolist() == list(range(32769))

    for hf in (
        GoodHashFunction.Mulshrolate2RX,
        GoodHashFunction.MultiplyXorShiftMultiplyRX,
    ):
        with build_table(
            [1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37],
            hash_function=hf,
            disable_odd_seeds=True,
            preserve_order=True,
        ) as raw_seeds_table:
            assert raw_seeds_table.disable_odd_seeds is True
            assert raw_seeds_table.index(1) == 0

    from perfecthash.online.rawdog_jit import build_rawdog_jit_table

    rawdog_keys = [1, 3, 5, 7, 11, 13, 17, 19]
    with build_rawdog_jit_table(
        rawdog_keys,
        GoodHashFunction.Mulshrolate2RX,
        disable_odd_seeds=True,
    ) as rawdog_raw_tbl:
        rawdog_indexes = [rawdog_raw_tbl.index(k) for k in rawdog_keys]
        assert len(set(rawdog_indexes)) == len(rawdog_keys)

    keys64 = [0] + [(1 << 42) | ((33 - i) << 17) for i in range(1, 33)]
    with build_table(
        keys64,
        hash_function=GoodHashFunction.MultiplyShiftRX,
        preserve_order=True,
        key_size_bytes=8,
        fast_range=True,
    ) as table64:
        assert table64.index(0) == 0
        assert table64.index_many(keys64) == list(range(len(keys64)))


@pytest.mark.parametrize("bits", [32, 64])
def test_exact_lookup_verifier_and_rows(bits: int) -> None:
    import ctypes as ct

    from perfecthash.online import jit

    key_type = ct.c_uint32 if bits == 32 else ct.c_uint64
    high = 1 << (bits - 1)
    keys = [high + 2 * i for i in range(48)]
    with jit.build_jit_table(
        keys,
        compact_pilot=True,
        keys_are_sorted=True,
        key_size_bytes=4 if bits == 32 else 8,
        compile_jit=False,
    ) as table:
        lookup = getattr(table._library, f"PhOnlineJitLookupExact{bits}")
        ordered = (key_type * len(keys))()
        rows = (ct.c_uint32 * len(keys))()
        for i, key in enumerate(keys):
            slot = table.index(key)
            ordered[slot] = key
            rows[slot] = 1000 + i
        verify = jit._PhOnlineJitVerify(
            SizeOfStruct=ct.sizeof(jit._PhOnlineJitVerify),
            NumberOfSlots=len(keys),
            Keys=ct.cast(ordered, ct.c_void_p),
            Rows=rows,
        )
        probes = (key_type * 3)(keys[-1], high + 1, keys[0])
        result = (ct.c_uint32 * len(probes))()
        assert lookup(table._table, probes, len(probes), ct.byref(verify), result) == 0
        assert list(result) == [1047, 0xFFFFFFFF, 1000]


def test_pilot_aes_exact_and_portable() -> None:
    from perfecthash.online.jit import build_jit_table

    with pytest.raises(ValueError, match="pilot_aes"):
        build_table([0, 1, 2], pilot_aes=True)

    keys = [0x7F0000000000 + (i << 12) for i in range(4097)]
    options = BuildTableOptions(
        algorithm=TableAlgorithm.PilotMphf, pilot_aes=True, key_size_bytes=8
    )
    with (
        build_table(keys, **options.model_dump()) as native,
        build_jit_table(
            keys,
            compact_pilot=True,
            pilot_aes=True,
            key_size_bytes=8,
            compile_jit=False,
        ) as portable,
        build_table(keys, algorithm="pilot_mphf", key_size_bytes=8) as stock,
    ):
        slots = native.index_many(keys)
        assert sorted(slots) == list(range(len(keys)))
        assert slots == portable.index_many(keys)
        assert slots != stock.index_many(keys)
        assert native.lookup_exact_many([*keys, keys[0] + 1]) == [*slots, 0xFFFFFFFF]


@pytest.mark.parametrize("mapping", ["default", "low64", "fold", "aes"])
def test_wide_pilot_mapping(mapping: str) -> None:
    keys = [(1 << 128) - 1, *range(1024, -1, -1)]
    options = BuildTableOptions(
        algorithm=TableAlgorithm.PilotMphf,
        key_size_bytes=16,
        pilot_try_low64=mapping == "low64",
        pilot_try_fold=mapping == "fold",
        pilot_aes=mapping == "aes",
    )
    with build_table(iter(keys), **options.model_dump()) as table:
        plan = table.get_downsize_plan128()
        if mapping == "aes":
            assert plan is None
        else:
            assert plan and plan.output_bits == 64
        # For both speculative mappings, this nonmember projects to zero.
        seed = 0x9E3779B97F4A7C15 if mapping == "fold" else 0
        if mapping in ("low64", "fold"):
            assert plan == DownsizePlan128((1 << 64) - 1, seed, 64, 64)
        miss = (1 << 64) | seed
        slots = table.index_many(keys)
        assert sorted(slots) == list(range(len(keys)))
        assert table.index(keys[0]) == table.find128(keys[0]) == slots[0]
        assert table.find128(miss) == 0xFFFFFFFF
        with pytest.raises(ValueError, match="uint128"):
            table.find128(1 << 128)
        out = array("I", [99]) * (len(keys) + 2)
        assert table.lookup_exact_many([*keys, miss], out=out) is out
        assert out.tolist() == [*slots, 0xFFFFFFFF, 99]
        out = array("I", [99]) * len(keys)
        assert table.index_into(iter(keys), out) == len(keys)
        assert out.tolist() == slots
        assert table.index_many([]) == table.lookup_exact_many([]) == []
    with pytest.raises(RuntimeError, match="closed"):
        table.find128(0)
    with pytest.raises(RuntimeError, match="closed"):
        table.get_downsize_plan128()


@pytest.mark.parametrize("fold", [False, True])
def test_wide_pilot_collision_fallback(fold: bool) -> None:
    seed = 0x9E3779B97F4A7C15 if fold else 0
    keys = [(1 << 64) | seed, *range(42)]
    options = BuildTableOptions(
        algorithm=TableAlgorithm.PilotMphf,
        key_size_bytes=16,
        pilot_try_low64=not fold,
        pilot_try_fold=fold,
    )
    with build_table(keys, **options.model_dump()) as table:
        plan = table.get_downsize_plan128()
        assert plan and plan != DownsizePlan128((1 << 64) - 1, seed, 64, 64)
        assert sorted(table.lookup_exact_many(keys)) == list(range(len(keys)))
    with pytest.raises(RuntimeError, match="0xE0040211"):
        build_table([*keys, 0], **options.model_dump())


@pytest.mark.parametrize("preserve", [False, True])
def test_wide_chm(preserve: bool) -> None:
    keys = [i << 64 for i in range(128, -1, -1)]
    with build_table(
        keys, key_size_bytes=16, preserve_order=preserve, large_pages=False
    ) as table:
        assert table.bipartite
        plan = table.get_downsize_plan128()
        assert plan and plan.mask >> 64 and plan.output_bits == 32
        ordered = keys if preserve else sorted(keys)
        assert table.index_many(ordered) == list(range(len(keys)))
        assert table.find128(ordered[0]) == 0
        assert table.lookup_exact_many([ordered[-1], 1]) == [len(keys) - 1, 0xFFFFFFFF]


@pytest.mark.parametrize(
    ("algorithm", "aes"),
    [("chm01", False), ("pilot_mphf", False), ("pilot_mphf", True)],
)
def test_wide_scalar_index(
    algorithm: str, aes: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = [0, *((i << 96) | (i + 1) for i in range(1, 65)), (1 << 128) - 1]
    with build_table(
        keys, algorithm=algorithm, key_size_bytes=16, pilot_aes=aes
    ) as table:
        assert (table.get_downsize_plan128() is None) == aes
        slots = table.index_many(keys)
        library = table._impl._library
        if not hasattr(library, "PhOnlineJitIndex128"):
            assert [table.index(key) for key in keys] == slots
            return
        scalar = Mock(wraps=library.PhOnlineJitIndex128)
        monkeypatch.setattr(library, "PhOnlineJitIndex128", scalar)
        monkeypatch.setattr(library, "PhOnlineJitIndex128Batch", None)
        for key, slot in zip(keys, slots, strict=True):
            assert table.index(key) == table.find128(key) == slot
        assert scalar.call_count == len(keys)
        scalar.return_value = jit.E_INVALIDARG
        with pytest.raises(RuntimeError, match="PhOnlineJitIndex128 failed"):
            table.index(keys[0])
    with pytest.raises(RuntimeError, match="closed"):
        table.index(0)


def test_wide_validation() -> None:
    keys = [1, 2, 3, 4]
    with pytest.raises(ValueError, match="128-bit CompactPilot"):
        build_table(keys, algorithm="pilot", key_size_bytes=8, pilot_try_fold=True)
    with pytest.raises(ValueError, match="128-bit CompactPilot"):
        build_table(keys, key_size_bytes=16, pilot_try_low64=True)
    for aes in (False, True):
        with pytest.raises(ValueError, match="mutually exclusive"):
            build_table(
                keys,
                algorithm="pilot",
                key_size_bytes=16,
                pilot_try_low64=True,
                pilot_try_fold=not aes,
                pilot_aes=aes,
            )
    for pages in (True, False):
        with pytest.raises(ValueError, match="large_pages"):
            build_table(keys, algorithm="pilot", key_size_bytes=16, large_pages=pages)
    with pytest.raises(ValueError, match="LLVM"):
        build_table(keys, key_size_bytes=16, backend="llvm_jit")
    with pytest.raises(ValueError, match="empty"):
        build_table([], key_size_bytes=16)
    with pytest.raises(ValueError, match="uint128"):
        build_table(array("Q", keys), key_size_bytes=16)
    with pytest.raises(TypeError, match="int"):
        build_table([True], key_size_bytes=16)
    with build_table(keys, key_size_bytes=16, exact=False) as table:
        assert table.index_many(keys) == list(range(len(keys)))
        assert table.index(1) == 0
        with pytest.raises(NotImplementedError, match="exact=True"):
            table.lookup_exact_many(keys)
        with pytest.raises(NotImplementedError, match="exact=True"):
            table.find128(1)
        with pytest.raises(ValueError, match="32-bit"):
            table.index_batch_streaming(keys)
        with pytest.raises(ValueError, match="uint128"):
            table.index_many([-1])
        with pytest.raises(TypeError, match="int"):
            table.index(True)
        with pytest.raises(ValueError, match="uint128"):
            table.index(-1)
        with pytest.raises(ValueError, match="uint128"):
            table.index(1 << 128)


@pytest.mark.parametrize(
    ("policy", "expected"), [(None, 0), (True, 1 << 12), (False, 1 << 13)]
)
@pytest.mark.parametrize("algorithm", ["chm01", "pilot_mphf"])
def test_large_page_flags(
    policy: bool | None, expected: int, algorithm: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    library, path = jit._load_jit_library()
    monkeypatch.setattr(jit, "_load_jit_library", Mock(return_value=(library, path)))
    create = Mock(wraps=library.PhOnlineJitCreateTable32Ex)
    monkeypatch.setattr(library, "PhOnlineJitCreateTable32Ex", create)
    with build_table(range(1, 65), algorithm=algorithm, large_pages=policy) as table:
        assert create.call_args.args[4]._obj.AsULong & (3 << 12) == expected
        assert table.lookup_exact_many([1, 65]) == [table.index(1), 0xFFFFFFFF]


def test_index_batch_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = array("I", (i * 2654435761 & 0xFFFFFFFF for i in range(4096)))
    with build_table(keys, bank1_ratio=0.5, preserve_order=True) as table:
        library = table._impl._library
        stream = Mock(wraps=library.PhOnlineJitIndex32BatchStreaming)
        monkeypatch.setattr(library, "PhOnlineJitIndex32BatchStreaming", stream)
        for count in (0, 1, 63, 64, 65, 257, len(keys)):
            probes = keys[:count]
            out = array("I", [99]) * (count + 1)
            assert table.index_batch_streaming(probes, out=out) is out
            stream.assert_called_once()
            assert out.tolist() == [*table.index_many(probes), 99]
            stream.reset_mock()
        assert table.index_batch_streaming(iter(keys)) == list(range(len(keys)))
        with pytest.raises(ValueError, match="overlap"):
            table.index_batch_streaming(keys, out=keys)
        monkeypatch.setattr(library, "PhOnlineJitIndex32BatchStreaming", None)
        with pytest.raises(
            NotImplementedError, match="PhOnlineJitIndex32BatchStreaming"
        ):
            table.index_batch_streaming(keys)
    with pytest.raises(RuntimeError, match="closed"):
        table.index_batch_streaming([])
    for algorithm in ("chm01", "pilot_mphf"):
        with (
            build_table(range(1, 65), algorithm=algorithm) as unsupported,
            pytest.raises(NotImplementedError, match="asymmetric"),
        ):
            unsupported.index_batch_streaming([])


@pytest.mark.parametrize("width", [4, 8, 16])
def test_sorted_legacy_constructor(
    monkeypatch: pytest.MonkeyPatch, width: Literal[4, 8, 16]
) -> None:
    library, path = jit._load_jit_library()
    monkeypatch.setattr(jit, "_load_jit_library", Mock(return_value=(library, path)))
    name = f"PhOnlineJitCreateTable{width * 8}Ex"
    monkeypatch.setattr(library, name, None)
    keys = [i << (8 * width - 32) for i in range(1, 65)]
    with jit.build_jit_table(keys, key_size_bytes=width) as online:
        assert not online.fast_range
        assert online.bipartite == (width == 16)
        assert online.index_many(keys) == list(range(len(keys)))
    with build_table(keys, keys_are_sorted=True, key_size_bytes=width) as table:
        assert not table.fast_range
        assert table.bipartite == (width == 16)
        assert table.index_many(keys) == list(range(len(keys)))
    with pytest.raises(ValueError, match="ascending"):
        build_table(reversed(keys), keys_are_sorted=True, key_size_bytes=width)
    with pytest.raises(NotImplementedError, match=name):
        build_table(keys, key_size_bytes=width, large_pages=False)
    with pytest.raises(NotImplementedError, match=name):
        build_table(keys, key_size_bytes=width, fast_range=True)
    with pytest.raises(NotImplementedError, match=name):
        jit.build_jit_table(keys, key_size_bytes=width, bank1_ratio=0.5)
    with pytest.raises(NotImplementedError, match=name):
        build_table(keys, key_size_bytes=width, bipartite=True)
    if width != 16:
        buf = array("I" if width == 4 else "Q", keys)
        with build_table(buf, keys_are_sorted=True, key_size_bytes=width) as table:
            assert table.index_many(buf) == list(range(len(keys)))
        buf[1] = buf[0]
        with pytest.raises(ValueError, match="ascending"):
            build_table(buf, keys_are_sorted=True, key_size_bytes=width)


def test_wide_optional_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    library, path = jit._load_jit_library()
    monkeypatch.setattr(jit, "_load_jit_library", Mock(return_value=(library, path)))
    monkeypatch.setattr(library, "PhOnlineJitCreateTable128Ex", None)
    keys = [i << 64 for i in range(64)]
    with build_table(keys, key_size_bytes=16) as table:
        assert table.find128(keys[-1]) == len(keys) - 1
        monkeypatch.setattr(library, "PhOnlineJitIndex128", None, raising=False)
        batch = Mock(wraps=library.PhOnlineJitIndex128Batch)
        monkeypatch.setattr(library, "PhOnlineJitIndex128Batch", batch)
        assert table.index(keys[-1]) == len(keys) - 1
        batch.assert_called_once()
        assert batch.call_args.args[2] == 1
        monkeypatch.setattr(library, "PhOnlineJitIndex128Batch", None)
        with pytest.raises(NotImplementedError, match="PhOnlineJitIndex128Batch"):
            table.index_many(keys)
        with pytest.raises(NotImplementedError, match="PhOnlineJitIndex128Batch"):
            table.index(keys[-1])
    with pytest.raises(NotImplementedError, match="PhOnlineJitCreateTable128Ex"):
        build_table(keys, algorithm="pilot", key_size_bytes=16)
    monkeypatch.setattr(library, "PhOnlineJitCreateTable128", None)
    with pytest.raises(NotImplementedError, match="PhOnlineJitCreateTable128"):
        build_table(keys, key_size_bytes=16)
    with build_table(range(1, 65)) as narrow:
        assert narrow.index(1) == 0
        with pytest.raises(ValueError, match="128-bit"):
            narrow.find128(1)
        with pytest.raises(ValueError, match="128-bit"):
            narrow.get_downsize_plan128()


def test_build_table_pilot_mphf_32_and_non_downsized_64_and_prefetch() -> None:
    with pytest.raises(ValueError, match="non-order-preserving"):
        build_table([0, 1, 2, 3], algorithm="pilot_mphf", preserve_order=True)

    with pytest.raises(ValueError, match="chm01"):
        build_table([0, 1, 2, 3], algorithm=TableAlgorithm.PilotMphf, fast_range=True)

    with pytest.raises(ValueError, match="chm01"):
        build_table(
            [0, 1, 2, 3],
            algorithm=TableAlgorithm.PilotMphf,
            disable_odd_seeds=True,
        )

    from perfecthash.online.jit import build_jit_table

    with pytest.raises(ValueError, match="chm01"):
        build_jit_table(
            [0, 1, 2, 3],
            GoodHashFunction.Mulshrolate2RX,
            compact_pilot=True,
            disable_odd_seeds=True,
        )

    keys32 = array(
        "I",
        [0] + [((i * 2654435761) ^ 0x9E3779B9) & 0xFFFFFFFF for i in range(1, 100000)],
    )
    out32 = array("I", [0]) * len(keys32)

    with build_table(
        memoryview(keys32),
        algorithm="pilot_mphf",
        vector_width=0,
        prefetch=True,
    ) as pilot32:
        assert pilot32.algorithm == TableAlgorithm.PilotMphf
        assert pilot32.prefetch is True
        assert pilot32.vector_width == 16
        assert 2.2 <= pilot32.bits_per_key <= 2.8
        assert pilot32.index_into(memoryview(keys32), out32) == len(keys32)
        assert set(out32.tolist()) == set(range(len(keys32)))
        assert pilot32.index(0) == out32[0]

    from perfecthash.online.jit import build_jit_table

    with build_jit_table([3, 7, 11, 19]) as list_jit_table:
        assert tuple(list_jit_table.keys) == (3, 7, 11, 19)
        assert list_jit_table.key_count == 4
    with build_jit_table(memoryview(array("I", [3, 7, 11, 19]))) as buf_jit_table:
        assert tuple(buf_jit_table.keys) == ()
        assert buf_jit_table.key_count == 4

    # Full-width non-downsized 64-bit keys spanning all 64 bits + literal 0 + UINT64_MAX
    keys64 = [0, 0xFFFFFFFFFFFFFFFF] + [
        ((i * 0x9E3779B97F4A7C15) ^ (i >> 17) ^ 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        for i in range(1, 2047)
    ]
    with build_table(
        keys64,
        algorithm=TableAlgorithm.PilotMphf,
        key_size_bytes=8,
        prefetch=True,
    ) as pilot64:
        indexes64 = pilot64.index_many(keys64)
        assert set(indexes64) == set(range(len(keys64)))
        assert pilot64.index(0) == indexes64[0]
        assert pilot64.index(0xFFFFFFFFFFFFFFFF) == indexes64[1]

    # Also test CHM01 with prefetch=True
    with build_table(
        [0, 7, 19, 42, 99, 1025, 65535] + [100000 + i for i in range(128)],
        hash_function=GoodHashFunction.Mulshrolate4RX,
        fast_range=True,
        preserve_order=True,
        prefetch=True,
    ) as chm_pref:
        assert chm_pref.prefetch is True
        assert chm_pref.index(0) == 0


def test_jit_solve_setters() -> None:
    from perfecthash.online import jit

    library, _ = jit._load_jit_library()
    context = jit._ContextPointer()
    assert library.PhOnlineJitOpen(ctypes.byref(context)) == 0
    try:
        seeds = (ctypes.c_uint32 * 2)(1, 1)
        assert library.PhOnlineJitSetCreateSeeds(context, seeds, 2) == 0
        assert library.PhOnlineJitSetCreateSeeds(context, None, 0) == 0
        assert library.PhOnlineJitSetCudaSolveOptions(context, 0, 1, 0) < 0
        assert library.PhOnlineJitSetCudaSolveOptions(context, 0, 1, 128) == 0
    finally:
        library.PhOnlineJitClose(context)


def test_jit_max_solve_attempts() -> None:
    from perfecthash.online.jit import build_jit_table

    for limit in (0, -1, 2**32, True):
        with pytest.raises(ValueError, match="max_solve_attempts"):
            build_jit_table([3, 7], max_solve_attempts=limit)
    with pytest.raises(ValueError, match="chm01"):
        build_jit_table([3, 7], max_solve_attempts=1, compact_pilot=True)
    with build_jit_table([3, 7], max_solve_attempts=128, compile_jit=False) as table:
        assert table.index_many([3, 7]) == [0, 1]


def test_stale_pre_cull_shared_library_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from perfecthash.online import jit as jit_mod
    from perfecthash.online import rawdog_jit as rawdog_mod
    from perfecthash.online.jit import OnlineLibraryNotFoundError

    class FakeVersionFn:
        def __init__(self, version: int) -> None:
            self._version = version
            self.argtypes: list[object] = []
            self.restype: object = None

        def __call__(self) -> int:
            return self._version

    class FakeUnversionedLib:
        pass

    class FakeV1Lib:
        def __init__(self) -> None:
            self.PhOnlineJitGetHashAbiVersion = FakeVersionFn(1)
            self.PhOnlineRawdogGetHashAbiVersion = FakeVersionFn(1)

    with pytest.raises(OnlineLibraryNotFoundError, match="predates hash ABI v4"):
        jit_mod._bind_jit_library(FakeUnversionedLib())  # type: ignore[arg-type]

    with pytest.raises(OnlineLibraryNotFoundError, match="reports hash ABI v1"):
        jit_mod._bind_jit_library(FakeV1Lib())  # type: ignore[arg-type]

    stale = FakeV1Lib()
    stale.PhOnlineJitGetHashAbiVersion = FakeVersionFn(2)
    with pytest.raises(OnlineLibraryNotFoundError, match="reports hash ABI v2"):
        jit_mod._bind_jit_library(stale)  # type: ignore[arg-type]

    stale.PhOnlineJitGetHashAbiVersion = FakeVersionFn(3)
    with pytest.raises(OnlineLibraryNotFoundError, match="hash ABI v3, expected v4"):
        jit_mod._bind_jit_library(stale)  # type: ignore[arg-type]

    dummy_so = tmp_path / "libStalePerfectHash.so"
    dummy_so.write_bytes(b"placeholder")

    monkeypatch.setattr(ctypes, "CDLL", lambda _p: FakeUnversionedLib())
    with pytest.raises(OnlineLibraryNotFoundError, match="predates RawDog hash ABI v3"):
        rawdog_mod._load_library(dummy_so)

    monkeypatch.setattr(ctypes, "CDLL", lambda _p: FakeV1Lib())
    with pytest.raises(OnlineLibraryNotFoundError, match="reports RawDog hash ABI v1"):
        rawdog_mod._load_library(dummy_so)

    stale.PhOnlineRawdogGetHashAbiVersion = FakeVersionFn(2)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: stale)
    with pytest.raises(
        OnlineLibraryNotFoundError, match="RawDog hash ABI v2, expected v3"
    ):
        rawdog_mod._load_library(dummy_so)
