# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Small, deterministic images exercise relocation without a compiler or SDK."""

from __future__ import annotations

import ctypes
import os
import struct
import sys
from mmap import ACCESS_READ, mmap
from pathlib import Path
from unittest.mock import Mock

import pytest

from perfecthash._telemetry import (
    INVALID_ORDINAL,
    TelemetryIndex,
    find_telemetry_library_path,
)
from perfecthash.scope import _pe as pe
from perfecthash.scope import capture
from perfecthash.scope.symbols import Mapping, discover, extract, resolve


def _pe_data() -> bytearray:
    data = bytearray(0x800)
    struct.pack_into("<2s58xI", data, 0, b"MZ", 64)
    struct.pack_into("<4sHHI8xH2xH", data, 64, b"PE\0\0", 0x8664, 2, 7, 240, 0x20B)
    opt = 64 + 24
    struct.pack_into("<Q24xI48xI", data, opt + 24, 0x140000000, 0x3000, 16)
    struct.pack_into("<II16xII", data, opt + 112, 0x2000, 120, 0x2100, 24)
    sections = opt + 240
    struct.pack_into(
        "<8sIIII12xI", data, sections, b".text", 512, 0x1000, 512, 0x200, 0x20000000
    )
    struct.pack_into(
        "<8sIIII", data, sections + 40, b".rdata", 1024, 0x2000, 1024, 0x400
    )
    # A data symbol, an exported leaf, an alias for an unwind start, a
    # forwarder and an ordinal-only entry. The name table is in ordinal order
    # only by coincidence in many real binaries.
    struct.pack_into("<5I", data, 0x414, 5, 2, 0x2028, 0x2040, 0x2048)
    struct.pack_into("<5I", data, 0x428, 0x2100, 0x10F0, 0x1000, 0x2060, 0x1100)
    struct.pack_into("<IIHH", data, 0x440, 0x2050, 0x2056, 2, 1)
    struct.pack_into("<11s", data, 0x450, b"Entry\0Leaf\0")
    struct.pack_into("<6I", data, 0x500, 0x1000, 0x1024, 1, 0x1030, 0x1040, 1)
    return data


def _pe(path: Path) -> Path:
    path.write_bytes(_pe_data())
    return path


def test_pe_unwind_and_exports(tmp_path: Path) -> None:
    symbols = extract(_pe(tmp_path / "app.exe"))
    assert symbols.target_arch == 1
    (image,) = symbols.modules
    assert image.build_id == "00000007-00003000"
    assert image.base_va == 0x140000000
    assert [
        (f.entry_va - image.base_va, f.byte_size, f.symbol) for f in symbols.functions
    ] == [
        (0x1000, 36, "Entry"),
        (0x1030, 16, ""),
        (0x10F0, 16, "Leaf"),
        (0x1100, 16, ""),
    ]


def _arm64_data(*, hybrid: bool) -> bytearray:
    data = _pe_data()
    entries = (
        (0x1000, 0x80000000 | (5 << 2) | 1),  # Packed
        (0x1038, (4 << 2) | 1),  # Spans two code ranges in the hybrid
        (0x1048, (7 << 2) | 2),  # Packed fragment
        (0x1070, 0x3000),  # Unmapped .xdata, followed by a valid entry
        (0x1080, 0x2140),  # Unpacked .xdata
        (0x10C0, 3),  # Reserved
        (0x10D0, 1),  # Empty
        (0x10F8, (4 << 2) | 1),  # Extends into the AMD64 range
        (0x1100, (6 << 2) | 1),  # Also an ordinal-only export
        (0x2000, (5 << 2) | 1),  # Non-executable
    )
    struct.pack_into("<I", data, 0x540, 0xA0040000 | 13)
    for index, entry in enumerate(entries):
        struct.pack_into("<II", data, 0x560 + index * 8, *entry)
    directories = 64 + 24 + 112
    if hybrid:
        # The ordinary exception directory describes x64 code (type 2).
        struct.pack_into("<6I", data, 0x500, 0x1100, 0x1124, 1, 0x1130, 0x1140, 1)
        # The load config points to the CHPEv2 metadata by VA.
        struct.pack_into("<II", data, directories + 10 * 8, 0x2200, 208)
        struct.pack_into("<I196xQ", data, 0x600, 208, 0x140002300)
        struct.pack_into(
            "<III52xII", data, 0x700, 2, 0x21C0, 4, 0x2160, len(entries) * 8
        )
        struct.pack_into(
            "<8I", data, 0x5C0, 0x1000, 0x40, 0x1041, 0xC0, 0x1102, 0x100, 0x2001, 0x100
        )
    else:
        struct.pack_into("<H", data, 68, 0xAA64)
        struct.pack_into("<II", data, directories + 3 * 8, 0x2160, len(entries) * 8)
    return data


def test_arm64_pe_unwind_and_exports(tmp_path: Path) -> None:
    path = tmp_path / "arm64.exe"
    path.write_bytes(_arm64_data(hybrid=False))
    symbols = extract(path)
    assert symbols.target_arch == 2
    base = symbols.modules[0].base_va
    assert [(f.entry_va - base, f.byte_size, f.symbol) for f in symbols.functions] == [
        (0x1000, 20, "Entry"),
        (0x1038, 16, ""),
        (0x1048, 28, ""),
        (0x1080, 52, ""),
        (0x10F0, 16, "Leaf"),
        (0x10F8, 16, ""),
        (0x1100, 24, ""),
    ]


def test_arm64ec_unwind_and_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pe, "_x64_windows", lambda: False)
    path = tmp_path / "hybrid.exe"
    path.write_bytes(_arm64_data(hybrid=True))
    with path.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as data:
        image = pe.PeImage(data)
    assert image.target_arch == 2
    assert image.functions == {
        0x1000: (20, "Entry"),
        0x1048: (28, ""),
        0x1080: (52, ""),
        0x10F0: (0, "Leaf"),
    }
    assert image.is_code_rva(0x10FF)
    assert not image.is_code_rva(0x1100)
    assert not image.is_code_rva(0x2000)
    (module,) = resolve((Mapping(path, image.base),), hook=True).modules
    assert module.function_count == 3


@pytest.mark.parametrize(
    ("x64_windows", "position", "value"),
    [
        (True, 0x700, 2),  # Even a valid hybrid uses x64 .pdata on x64 Windows
        (False, 0x700, 1),  # Unsupported metadata version
        (False, 0x704, 0),  # Missing code map
        (False, 0x708, 0),  # No code map entries
        (False, 0x740, 0),  # Missing extra table
        (False, 0x744, 0),  # Empty extra table
        (False, 0x744, 9),  # Partial runtime function
    ],
)
def test_hybrid_x64_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    x64_windows: bool,
    position: int,
    value: int,
) -> None:
    monkeypatch.setattr(pe, "_x64_windows", lambda: x64_windows)
    data = _arm64_data(hybrid=True)
    struct.pack_into("<I", data, position, value)
    path = tmp_path / "hybrid.exe"
    path.write_bytes(data)
    symbols = extract(path)
    assert symbols.target_arch == 1
    base = symbols.modules[0].base_va
    assert [(f.entry_va - base, f.byte_size, f.symbol) for f in symbols.functions] == [
        (0x1000, 16, "Entry"),
        (0x10F0, 16, "Leaf"),
        (0x1100, 36, ""),
        (0x1130, 16, ""),
    ]


def _elf(
    path: Path, *, stripped: bool, hidden_size: int = 24, hidden_addr: int = 0x400140
) -> Path:
    data = bytearray(0x800)
    struct.pack_into("<6s10xHH12xQQ", data, 0, b"\x7fELF\x02\x01", 3, 62, 64, 0x400)
    struct.pack_into("<4H", data, 54, 56, 3, 64, 4 if stripped else 5)
    struct.pack_into("<IIQQ8xQQ", data, 64, 1, 5, 0, 0x400000, 0x800, 0x800)
    struct.pack_into("<I4xQ16xQ", data, 120, 4, 0x180, 20)
    struct.pack_into("<I4xQQ8xQ", data, 176, 0x6474E550, 0x200, 0x400200, 20)
    struct.pack_into("<III4s4s", data, 0x180, 4, 4, 3, b"GNU\0", b"ABCD")
    # The hidden entry at +0x140 comes only from its .eh_frame FDE after strip.
    struct.pack_into("<4s4xIii", data, 0x200, b"\x01\x1b\x03\x3b", 1, -0xC0, 0x20)
    struct.pack_into("<IIiI", data, 0x220, 12, 4, -0xE8, 24)
    struct.pack_into("<4xIQ", data, 0x440, 1, 6)
    struct.pack_into("<4xI16xQQ", data, 0x480, 3, 0x300, 16)
    struct.pack_into("<15s", data, 0x300, b"\0Public\0Hidden\0")
    for i, (tag, name, addr) in enumerate([(11, 1, 0x400100), (2, 8, hidden_addr)]):
        table = 0x340 + i * 48
        struct.pack_into("<4xI16xQQI12xQ", data, 0x4C0 + i * 64, tag, table, 48, 2, 24)
        size = hidden_size if tag == 2 else 24
        struct.pack_into("<IBxHQQ", data, table + 24, name, 2, 1, addr, size)
    path.write_bytes(data)
    return path


@pytest.mark.parametrize("stripped", [True, False])
def test_elf_tables_and_stripped_unwind(tmp_path: Path, stripped: bool) -> None:
    path = _elf(tmp_path / "program", stripped=stripped)
    symbols = extract(path)
    assert symbols.modules[0].build_id == "41424344"
    public, hidden = symbols.functions
    assert (public.entry_va, public.symbol) == (0x400100, "Public")
    assert (hidden.entry_va, hidden.byte_size) == (0x400140, 24)
    assert hidden.symbol == ("" if stripped else "Hidden")
    loaded = resolve((Mapping(path, 0x70000000), Mapping(path, 0x70010000, 1)))
    assert len(loaded.modules) == 1
    assert loaded.functions[0].entry_va == 0x70000100


def test_elf_partial_static_table_keeps_unwind_only_entries(tmp_path: Path) -> None:
    path = _elf(
        tmp_path / "program", stripped=False, hidden_size=20, hidden_addr=0x400180
    )
    assert [(f.entry_va, f.byte_size, f.symbol) for f in extract(path).functions] == [
        (0x400100, 24, "Public"),
        (0x400140, 24, ""),
        (0x400180, 20, "Hidden"),
    ]


@pytest.mark.parametrize(("symbol_size", "expected"), [(0, 24), (20, 20)])
def test_elf_unwind_fills_only_missing_symbol_size(
    tmp_path: Path, symbol_size: int, expected: int
) -> None:
    path = _elf(tmp_path / "program", stripped=False, hidden_size=symbol_size)
    _, hidden = extract(path).functions
    assert (hidden.entry_va, hidden.symbol, hidden.byte_size) == (
        0x400140,
        "Hidden",
        expected,
    )


def test_capture_batches_distinct_sampled_pcs(tmp_path: Path) -> None:
    a, b = _pe(tmp_path / "a.dll"), _pe(tmp_path / "b.dll")
    table = resolve((Mapping(a, 0x10000), Mapping(b, 0x20000)))
    index = Mock(spec=TelemetryIndex)
    miss = INVALID_ORDINAL
    index.resolve_containing_batch.return_value = [0, 0, miss, 4, 1]
    # Repeated interior, exact entry, padding, removed module, unmapped, interior.
    pcs = (0x11001, 0x11001, 0x11000, 0x11024, 0x21003, 0, 0x11031)
    window = capture.Window(0, 10, pcs, frozenset({0x20000}))
    assert capture._resolve(table, index, window) == {0: 3, 1: 1}
    assert capture._resolve(table, index, capture.Window(10, 10, (0,))) == {}
    index.lookup_batch.assert_not_called()
    index.resolve_containing_batch.assert_called_once()
    assert list(index.resolve_containing_batch.call_args.args[0]) == [
        table.normalize(pc) for pc in (0x11001, 0x11000, 0x11024, 0x21003, 0x11031)
    ]
    index.resolve_containing_function.assert_not_called()


def test_aslr_stable_ordinals_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PERFECTHASH_CACHE_DIR", str(tmp_path))
    a, b = _pe(tmp_path / "a.dll"), _pe(tmp_path / "b.dll")
    one = resolve((Mapping(a, 0x10000), Mapping(b, 0x20000)), workers=2)
    two = resolve((Mapping(b, 0x30000), Mapping(a, 0x40000)), workers=2)
    assert one.normalize(0x14000) == one.normalize(0) == 0
    keys = tuple(one.normalize(fn.entry_va) for fn in one.functions)
    assert keys == tuple(two.normalize(fn.entry_va) for fn in two.functions)
    assert tuple(sorted(set(keys))) == keys
    if find_telemetry_library_path() is not None:
        with one.normalized_index() as cold, two.normalized_index() as warm:
            assert not cold.cache_hit and warm.cache_hit
            assert warm.lookup_batch(keys) == tuple(range(len(keys)))
            assert warm.resolve_containing_function(two.normalize(0x31002)) == 4
            window = capture.Window(0, 10, (0x31002, 0x41000, 0x31002, 0x31024))
            assert capture._resolve(two, warm, window) == {0: 1, 4: 2}
        assert len(list(tmp_path.glob("*.phtbl"))) == 1


@pytest.mark.skipif(sys.platform not in {"linux", "win32"}, reason="live discovery")
def test_live_python_module() -> None:
    entry = ctypes.cast(ctypes.pythonapi.Py_Initialize, ctypes.c_void_p).value
    symbols = discover(os.getpid(), workers=2)
    assert entry is not None and symbols.normalize(entry)
    assert any(fn.entry_va == entry for fn in symbols.functions)


@pytest.mark.parametrize("header", [b"MZ", b"\x7fELF\x02\x01", b"invalid"])
def test_reject_truncated_images(tmp_path: Path, header: bytes) -> None:
    path = tmp_path / "binary"
    path.write_bytes(header)
    with pytest.raises(ValueError):
        extract(path)
    with pytest.raises(ValueError, match="no executable images"):
        resolve((Mapping(path, 0x1000),))
