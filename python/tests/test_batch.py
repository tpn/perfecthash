# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ctypes
import os
from array import array
from unittest.mock import Mock

import pytest

from perfecthash import GoodHashFunction, build_table
from perfecthash.online import (
    build_jit_table,
    build_rawdog_table,
    find_default_jit_library_path,
    jit,
    rawdog_jit,
)

pytestmark = pytest.mark.skipif(
    find_default_jit_library_path() is None,
    reason="PerfectHash shared library not found for batch tests.",
)


def require_exact(bits: int = 32) -> None:
    if os.getenv("GITHUB_ACTIONS") != "true":
        library, _ = jit._load_jit_library()
        if not hasattr(library, f"PhOnlineJitLookupExact{bits}"):
            pytest.skip(f"The selected ABI-v2 library predates {bits}-bit exact lookup")


@pytest.mark.parametrize("algorithm", ["chm01", "pilot_mphf"])
@pytest.mark.parametrize("bits", [32, 64])
def test_batch_slots_and_misses(algorithm: str, bits: int) -> None:
    high = 1 << (bits - 1)
    keys = [high + 2 * i + 1 for i in range(257, 0, -1)]
    if algorithm == "pilot_mphf":
        keys[-2:] = [0, (1 << bits) - 1]
    source = array("I" if bits == 32 else "Q", keys)
    with build_table(
        source, algorithm=algorithm, key_size_bytes=4 if bits == 32 else 8
    ) as table:
        slots = [table.index(k) for k in keys]
        assert table.index_many(memoryview(source)) == slots
        assert table.index_many(iter(keys)) == slots

        require_exact(bits)
        # This miss aliases a member after CHM downsizing. Verify the full key
        # and preserve the original members even if the source buffer changes.
        miss = keys[0] ^ (high >> 1)
        source[0] = miss
        probes = array(source.typecode, [miss, *keys, keys[0]])
        expected = [0xFFFFFFFF, *slots, slots[0]]
        out = array("I", [99]) * (len(probes) + 1)
        assert table.lookup_exact_many(probes, out=out) is out
        assert out.tolist() == [*expected, 99]
        assert table.lookup_exact_many(iter(probes)) == expected


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("compact_pilot", [False, True])
def test_single_native_call_without_copies(
    bits: int, compact_pilot: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_exact(bits)
    np = pytest.importorskip("numpy")
    keys = np.arange(1, 8196, 2, dtype=np.uint32 if bits == 32 else np.uint64)
    out = np.empty(keys.size, dtype=np.uint32)
    with build_jit_table(
        keys,
        key_size_bytes=4 if bits == 32 else 8,
        compact_pilot=compact_pilot,
        preserve_order=not compact_pilot,
    ) as table:
        expected = np.array([table.index(int(key)) for key in keys], dtype=np.uint32)
        keys.flags.writeable = False
        for query, name in (
            (table.index_many, f"PhOnlineJitIndex{bits}Batch"),
            (table.lookup_exact_many, f"PhOnlineJitLookupExact{bits}"),
        ):
            native = Mock(wraps=getattr(table._library, name))
            monkeypatch.setattr(table._library, name, native)
            out.fill(0xFFFFFFFF)
            assert query(keys, out=out) is out
            native.assert_called_once()
            args = native.call_args.args
            assert ctypes.cast(args[1], ctypes.c_void_p).value == keys.ctypes.data
            assert ctypes.cast(args[-1], ctypes.c_void_p).value == out.ctypes.data
            np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("enabled", [True, False])
def test_pilot_deep_prefetch_flag(
    enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    library, path = jit._load_jit_library()
    monkeypatch.setattr(jit, "_load_jit_library", Mock(return_value=(library, path)))
    compile_table = library.PhOnlineJitCompileTableEx
    attempts: list[tuple[bool, int]] = []

    def record_compile(*args: object) -> int:
        flags = args[5]
        assert isinstance(flags, ctypes.c_uint32)
        deep = bool(flags.value & jit.PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH)
        result = int(compile_table(*args))
        attempts.append((deep, result))
        return result

    monkeypatch.setattr(library, "PhOnlineJitCompileTableEx", record_compile)

    with build_table(
        range(1, 258), algorithm="pilot_mphf", deep_prefetch_batch=enabled
    ) as table:
        if enabled and attempts[0][1] < 0:
            # The CPU or executable mapping policy can rule out D32.
            assert attempts[0][0] and attempts[1:] == [(False, 0)]
        else:
            assert attempts == [(enabled, 0)]
        require_exact()
        assert table.lookup_exact_many([1, 258]) == [table.index(1), 0xFFFFFFFF]


@pytest.mark.parametrize("exact", [False, True])
def test_batch_buffers_and_lifetime(exact: bool) -> None:
    if exact:
        require_exact()
    np = pytest.importorskip("numpy")
    keys = np.arange(1, 9, dtype=np.uint32)
    with build_table(keys) as table:
        query = table.lookup_exact_many if exact else table.index_many
        assert query(keys[:0]) == []
        assert query([], out=keys) is keys
        for bad in (
            keys[::2],
            keys.reshape(2, 4),
            keys.view(np.int32),
            keys.view(np.uint64),
            keys.view(keys.dtype.newbyteorder()),
            np.frombuffer(bytearray(33), dtype=np.uint32, offset=1),
        ):
            with pytest.raises(ValueError):
                query(bad)
            with pytest.raises(ValueError):
                query([1], out=bad)
        with pytest.raises(ValueError):
            query(keys, out=memoryview(keys.copy()).toreadonly())
        with pytest.raises(ValueError):
            query(keys, out=keys[:-1].copy())
        with pytest.raises(ValueError):
            query(keys[:-1], out=keys[1:])
    with pytest.raises(RuntimeError, match="closed"):
        query([])


def test_exact_opt_out_and_legacy_index(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = array("I", [37, 13, 1, 53, 7, 19, 41, 3])
    with build_table(keys, exact=False) as table:
        with pytest.raises(NotImplementedError, match="exact=True"):
            table.lookup_exact_many(keys)
        assert table.index_many(keys) == [table.index(k) for k in keys]

    with build_jit_table(keys) as online:
        monkeypatch.setattr(
            online._library, "PhOnlineJitIndex32Batch", None, raising=False
        )
        assert online.index_many(keys) == [online.index(k) for k in keys]


@pytest.mark.parametrize(
    "bad",
    [
        memoryview(b"abcd").cast("B", shape=(2, 2)),
        memoryview(b"abcd")[::2],
        memoryview(b"a").cast("B", shape=()),
    ],
)
def test_invalid_byte_view(bad: memoryview) -> None:
    with pytest.raises(ValueError, match="1D contiguous"):
        build_table(bad)
    with pytest.raises(ValueError, match="1D contiguous"):
        build_rawdog_table(bad, GoodHashFunction.MultiplyShiftR)
    with build_table(range(1, 34)) as table:
        with pytest.raises(ValueError, match="1D contiguous"):
            table.index_many(bad)
        require_exact()
        with pytest.raises(ValueError, match="1D contiguous"):
            table.lookup_exact_many(bad)


@pytest.mark.parametrize("exact", [False, True])
def test_short_output_bounds_iterator_consumption(exact: bool) -> None:
    if exact:
        require_exact()
    with build_table(range(1, 34)) as table:
        query = table.lookup_exact_many if exact else table.index_many
        keys = iter(range(1, 34))
        out = array("I", [99])
        with pytest.raises(ValueError, match="output buffer too small"):
            query(keys, out=out)
        assert next(keys) == 3
        assert out[0] == 99


@pytest.mark.parametrize("exact", [False, True])
def test_invalid_output_does_not_consume_keys(exact: bool) -> None:
    if exact:
        require_exact()
    with build_table(range(1, 34)) as table:
        query = table.lookup_exact_many if exact else table.index_many
        for out in (
            memoryview(array("I", [0])).toreadonly(),
            memoryview(array("f", [0])),
            memoryview(bytearray(5))[1:].cast("I"),
        ):
            keys = iter([7])
            with pytest.raises(ValueError):
                query(keys, out=out)
            assert next(keys) == 7


@pytest.mark.parametrize(
    "keys",
    [
        bytes(range(1, 34)),
        bytearray(range(1, 34)),
        array("B", range(1, 34)),
        memoryview(bytes(range(1, 34))),
        memoryview(bytes(range(1, 34))).cast("@b"),
        memoryview(bytes(range(1, 34))).cast("@B"),
        memoryview((ctypes.c_ubyte * 33)(*range(1, 34))),
        memoryview((ctypes.c_byte * 33)(*range(1, 34))),
    ],
)
def test_byte_iterables(keys: bytes | bytearray | array[int] | memoryview) -> None:
    with build_rawdog_table(keys, GoodHashFunction.MultiplyShiftR) as rawdog:
        assert rawdog.index_many(keys) == [rawdog.index(k) for k in range(1, 34)]
    with build_table(keys, preserve_order=True) as table:
        assert table.index_many(keys) == list(range(len(keys)))
        require_exact()
        assert table.lookup_exact_many(keys) == list(range(len(keys)))


def test_signed_byte_view_range() -> None:
    with (
        build_table(range(1, 34)) as table,
        pytest.raises(ValueError, match="out of uint32 range"),
    ):
        table.index_many(memoryview((ctypes.c_byte * 1)(-1)))


def test_rawdog_batch() -> None:
    keys = array("I", [37, 13, 1, 53, 7, 19, 41, 3])
    out = memoryview(array("I", [0]) * len(keys))
    with build_rawdog_table(keys, GoodHashFunction.MultiplyShiftR) as table:
        assert table.index_many(keys, out=out) is out
        assert out.tolist() == table.indexes(keys) == [table.index(k) for k in keys]


@pytest.mark.parametrize("error", [jit.E_INVALIDARG, jit.PH_E_NOT_IMPLEMENTED])
def test_pilot_legacy_prefetch(error: int, monkeypatch: pytest.MonkeyPatch) -> None:
    library, path = jit._load_jit_library()
    monkeypatch.setattr(jit, "_load_jit_library", Mock(return_value=(library, path)))
    compile_table = library.PhOnlineJitCompileTableEx
    attempts: list[int] = []

    def legacy(*args: object) -> int:
        flags = args[5]
        assert isinstance(flags, ctypes.c_uint32)
        attempts.append(flags.value)
        if flags.value & jit.PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH:
            return error
        assert flags.value == jit.PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH
        return int(compile_table(*args))

    monkeypatch.setattr(library, "PhOnlineJitCompileTableEx", legacy)
    monkeypatch.setattr(library, "PhOnlineJitPrepareExactEntries", None, raising=False)
    with build_jit_table(range(1, 258), compact_pilot=True, prefetch=True) as table:
        prefetch = jit.PH_ONLINE_JIT_COMPILE_FLAG_PREFETCH_BATCH
        assert attempts == [
            prefetch | jit.PH_ONLINE_JIT_COMPILE_FLAG_DEEP_PREFETCH_BATCH,
            prefetch,
        ]
        if table.effective_backend_id == jit.PH_ONLINE_JIT_BACKEND_AUTO:
            assert table.effective_vector_width == 1
        else:
            assert table.effective_vector_width == 16
        require_exact()
        assert table.lookup_exact_many([1, 258]) == [table.index(1), 0xFFFFFFFF]


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("bad_slot", [0, 33])
def test_legacy_exact_invalid_slots(
    bits: int, bad_slot: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_exact(bits)
    library, path = jit._load_jit_library()
    monkeypatch.setattr(jit, "_load_jit_library", Mock(return_value=(library, path)))
    monkeypatch.setattr(library, "PhOnlineJitPrepareExactEntries", None, raising=False)

    def invalid_batch(
        table: object, keys: object, count: object, out: ctypes.Array[ctypes.c_uint32]
    ) -> int:
        out[:] = [*range(32), bad_slot]
        return 0

    monkeypatch.setattr(
        library, f"PhOnlineJitIndex{bits}Batch", invalid_batch, raising=False
    )
    with pytest.raises(RuntimeError, match="PhOnlineJitPrepareExactEntries"):
        build_jit_table(range(1, 34), key_size_bytes=4 if bits == 32 else 8)


def test_legacy_exact_wide_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    require_exact(64)
    library, path = jit._load_jit_library()
    monkeypatch.setattr(jit, "_load_jit_library", Mock(return_value=(library, path)))
    monkeypatch.setattr(library, "PhOnlineJitPrepareExactEntries", None, raising=False)
    keys = [(1 << 45) + i for i in range(1, 34)]
    with build_jit_table(keys, key_size_bytes=8, preserve_order=True) as table:
        assert table.keys[-1] is keys[-1]
        assert table.lookup_exact_many([keys[-1], keys[4], 5]) == [32, 4, 0xFFFFFFFF]


def test_arrow_buffers() -> None:
    require_exact(64)
    arrow = pytest.importorskip("pyarrow")
    keys = array("Q", [2**48 + i for i in range(1, 34)])
    probes = arrow.py_buffer(keys.tobytes())
    out = arrow.allocate_buffer(4 * len(keys))
    with build_table(keys, key_size_bytes=8, preserve_order=True) as table:
        assert table.lookup_exact_many(probes, out=out) is out
        assert memoryview(out).cast("I").tolist() == list(range(len(keys)))
        with pytest.raises(ValueError):
            table.index_many(probes.slice(0, probes.size - 1))


def test_exact_unsupported_table(monkeypatch: pytest.MonkeyPatch) -> None:
    library, path = jit._load_jit_library()
    monkeypatch.setattr(jit, "_load_jit_library", Mock(return_value=(library, path)))
    monkeypatch.setattr(
        library,
        "PhOnlineJitLookupExact32",
        Mock(return_value=jit.PH_E_NOT_IMPLEMENTED),
        raising=False,
    )
    prepare = Mock()
    monkeypatch.setattr(
        library, "PhOnlineJitPrepareExactEntries", prepare, raising=False
    )
    with build_jit_table(range(1, 34)) as online:
        prepare.assert_not_called()
        assert online.index_many([1]) == [online.index(1)]
        with pytest.raises(NotImplementedError):
            online.lookup_exact_many([1])


@pytest.mark.parametrize(
    ("rawdog", "stage"),
    [
        (True, "open"),
        (False, "open"),
        (True, "compile"),
        (False, "compile"),
        (False, "exact"),
    ],
)
def test_interrupt_releases_handles(
    rawdog: bool, stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if rawdog:
        library = rawdog_jit._load_library()
        monkeypatch.setattr(rawdog_jit, "_load_library", Mock(return_value=library))
        prefix = "PhOnlineRawdog"
    else:
        library, path = jit._load_jit_library()
        monkeypatch.setattr(
            jit, "_load_jit_library", Mock(return_value=(library, path))
        )
        prefix = "PhOnlineJit"

    release = Mock(wraps=getattr(library, prefix + "ReleaseTable"))
    close = Mock(wraps=getattr(library, prefix + "Close"))
    monkeypatch.setattr(library, prefix + "ReleaseTable", release)
    monkeypatch.setattr(library, prefix + "Close", close)
    interrupt = Mock(side_effect=KeyboardInterrupt)
    if stage == "open":
        open_context = getattr(library, prefix + "Open")

        def interrupt_open(pointer: object) -> None:
            result = open_context(pointer)
            assert result == 0
            interrupt()

        monkeypatch.setattr(library, prefix + "Open", interrupt_open)
    elif stage == "exact":
        monkeypatch.setattr(jit.OnlineJitTable, "_prepare_exact", interrupt)
    else:
        compile_name = "CompileTable" if rawdog else "CompileTableEx"
        monkeypatch.setattr(library, prefix + compile_name, interrupt, raising=False)

    with pytest.raises(KeyboardInterrupt):
        if rawdog:
            build_rawdog_table(range(1, 34), GoodHashFunction.MultiplyShiftR)
        else:
            build_jit_table(range(1, 34))
    interrupt.assert_called_once()
    if stage == "open":
        release.assert_not_called()
    else:
        release.assert_called_once()
    close.assert_called_once()
