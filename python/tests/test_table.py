from __future__ import annotations

import ctypes
import os
from array import array
from pathlib import Path

import pytest

from perfecthash import BuildTableOptions, TableAlgorithm, TableBackend, build_table
from perfecthash.hash_functions import GOOD_HASH_FUNCTIONS, GoodHashFunction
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


def test_build_table_auto_selects_backend(expected_backend: TableBackend) -> None:
    keys = [1, 3, 5, 7, 11, 13, 17, 19]

    with build_table(
        keys,
        hash_function="MultiplyShiftR",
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


def test_build_table_rejects_zero_key_and_bool_and_closed_use() -> None:
    with pytest.raises(RuntimeError):
        build_table([0, 1, 2, 3, 4, 5, 6, 7])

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

    with pytest.raises(OnlineLibraryNotFoundError, match="predates hash ABI v3"):
        jit_mod._bind_jit_library(FakeUnversionedLib())  # type: ignore[arg-type]

    with pytest.raises(OnlineLibraryNotFoundError, match="reports hash ABI v1"):
        jit_mod._bind_jit_library(FakeV1Lib())  # type: ignore[arg-type]

    stale = FakeV1Lib()
    stale.PhOnlineJitGetHashAbiVersion = FakeVersionFn(2)
    with pytest.raises(OnlineLibraryNotFoundError, match="reports hash ABI v2"):
        jit_mod._bind_jit_library(stale)  # type: ignore[arg-type]

    dummy_so = tmp_path / "libStalePerfectHash.so"
    dummy_so.write_bytes(b"placeholder")

    monkeypatch.setattr(ctypes, "CDLL", lambda _p: FakeUnversionedLib())
    with pytest.raises(OnlineLibraryNotFoundError, match="predates RawDog hash ABI v2"):
        rawdog_mod._load_library(dummy_so)

    monkeypatch.setattr(ctypes, "CDLL", lambda _p: FakeV1Lib())
    with pytest.raises(OnlineLibraryNotFoundError, match="reports RawDog hash ABI v1"):
        rawdog_mod._load_library(dummy_so)
