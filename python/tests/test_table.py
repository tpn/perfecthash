from __future__ import annotations

from array import array

import pytest

from perfecthash import BuildTableOptions, TableBackend, build_table
from perfecthash.hash_functions import GoodHashFunction
from perfecthash.online.rawdog_jit import find_default_rawdog_jit_library_path

pytestmark = pytest.mark.skipif(
    find_default_rawdog_jit_library_path() is None,
    reason="PerfectHash shared library not found for Table API tests.",
)


def test_build_table_auto_selects_rawdog_jit() -> None:
    keys = [1, 3, 5, 7, 11, 13, 17, 19]

    with build_table(
        keys,
        hash_function="MultiplyShiftR",
    ) as table:
        indexes = table.index_many(keys)

    assert table.backend == TableBackend.RawdogJit
    assert table.hash_function == GoodHashFunction.MultiplyShiftR
    assert table.key_count == len(keys)
    assert table.vector_width >= 1
    assert len(indexes) == len(set(indexes))


def test_build_table_accepts_explicit_options_model() -> None:
    keys = [37, 13, 1, 53, 7, 19, 41, 3]
    options = BuildTableOptions(
        hash_function=GoodHashFunction.MultiplyShiftR,
        backend=TableBackend.RawdogJit,
    )

    with build_table(
        keys,
        hash_function=options.hash_function,
        backend=options.backend,
        library_path=options.library_path,
    ) as table:
        assert len(table.index_many(keys)) == len(keys)


def test_build_table_preserve_order_runtime_option() -> None:
    keys = [
        9001, 42, 777, 3, 65531, 19, 1025, 88, 513,
        7, 12345, 29, 4099, 61, 17, 99, 5,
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
