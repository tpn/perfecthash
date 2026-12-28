# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Portable profile fixtures and real MMAP translation when telemetry is present."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from perfecthash import _telemetry
from perfecthash._freethreading import is_gil_enabled
from perfecthash.bolt.elf_symbols import Symbol, read_symbols
from perfecthash.bolt.fdata import convert, format_profile
from perfecthash.bolt.order import order_symbols
from perfecthash.bolt.profiles import Profile, load_profile
from perfecthash.cli import app
from perfecthash.ui.phscope_io import FunctionRecord, ModuleRecord, ScopeArtifact


def _elf(binary: Path, base: int) -> None:
    """An ELF64 PT_LOAD, .text, .symtab (reverse locals) and .strtab."""
    image = bytearray(1024)
    image[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HHIQQQ", image, 16, 2 if base else 3, 62, 1, base + 128, 64, 256)
    struct.pack_into("<5H", image, 52, 64, 56, 1, 64, 4)
    struct.pack_into("<II6Q", image, 64, 1, 5, 0, base, base, 1024, 1024, 4096)
    struct.pack_into("<II4Q", image, 320, 0, 1, 6, base + 128, 128, 128)
    struct.pack_into("<II4QIIQQ", image, 384, 0, 2, 0, 0, 512, 96, 3, 3, 8, 24)
    struct.pack_into("<II4Q", image, 448, 0, 3, 0, 0, 608, 16)
    for i, va in enumerate((160, 128, 192), 1):
        local = i != 3
        struct.pack_into(
            "<IBBHQQ",
            image,
            512 + 24 * i,
            1 if local else 7,
            2 if local else 18,
            0,
            1,
            base + va,
            32,
        )
    image[608:620] = b"\0local\0main\0"
    binary.write_bytes(image)


@pytest.mark.parametrize("base", [0, 0x400000])
@pytest.mark.parametrize("encoding", [0, 1])
def test_scope_cli(tmp_path: Path, base: int, encoding: int) -> None:
    binary, trace, output = (tmp_path / n for n in ("demo", "events", "out.fdata"))
    _elf(binary, base)
    symbols = read_symbols(binary)
    assert [s.bolt_name for s in symbols] == ["local/1", "local/2", "main"]
    load = 0 if base else 0x80000000
    scope = ScopeArtifact(
        [ModuleRecord(0, 10, "other"), ModuleRecord(load, 1024, "/bin/demo")],
        [FunctionRecord(1, 4, 0, "main")]
        + [FunctionRecord(load + s.va, s.size, 1, s.name) for s in symbols],
    )
    scope.append_epoch([100, 2, 1, 0])
    scope.append_epoch([5, 0, 4, 6])
    scope.write(trace, encoding=encoding)
    runner = CliRunner()
    options = ["--binary", str(binary), "-o", str(output), "--workers", "4"]
    args = ["bolt", "fdata", str(trace), *options]
    result = runner.invoke(app, [*args, "--require-nogil"])
    assert result.exit_code == (2 if is_gil_enabled() else 0), result.output
    assert runner.invoke(app, args).exit_code == 0
    alias = runner.invoke(app, ["bolt", "fdata", "--perf-data", str(trace), *options])
    assert alias.exit_code == 0, alias.output
    assert output.read_bytes() == b"no_lbr\n1 local/1 0 2\n1 local/2 0 5\n1 main 0 6\n"
    result = runner.invoke(
        app, ["bolt", "order", str(trace), *options, "--strategy", "frequency"]
    )
    assert result.exit_code == 0, result.output
    assert output.read_text().splitlines() == ["main", "local"]
    assert runner.invoke(app, [*args, "--perf-data", str(trace)]).exit_code == 2
    with pytest.raises(ValueError, match="overwrite"):
        convert(trace, binary, binary, 1)


def test_branch_format() -> None:
    symbols = (Symbol("init", 0, 123, "init/1"), Symbol("a b", 128, 45, "a b\\c"))
    edges = struct.pack("@IIIIQQ", 0, 0x3A, 1, 0xB, 123, 9)
    edges += struct.pack("@IIIIQQ", 1, 16, 0, 0, 1, 0)
    profile = Profile(symbols, (), edges)
    for workers in (1, 2, 16):
        count, data = format_profile(profile, workers)
        assert count == 2
        assert b"".join(data) == (
            b"1 init/1 3a 1 a\\ b\\\\c b 9 123\n1 a\\ b\\\\c 10 1 init/1 0 0 1\n"
        )


def test_invalid_input(tmp_path: Path) -> None:
    image = tmp_path / "bad"
    image.write_bytes(b"not a trace")
    with pytest.raises(ValueError, match="PHSCOPE1"):
        load_profile(image, image, 1)
    with pytest.raises(ValueError, match="ELF64"):
        read_symbols(image)
    _elf(image, 0)
    image.write_bytes(image.read_bytes()[:550])
    with pytest.raises(ValueError, match="symbol"):
        read_symbols(image)
    with pytest.raises(ValueError, match="workers"):
        load_profile(image, image, 65)


def test_pe_order(tmp_path: Path) -> None:
    binary, trace, output = (tmp_path / n for n in ("app.exe", "trace", "order"))
    binary.write_bytes(b"MZ" + bytes(58) + struct.pack("<I4s20xH", 64, b"PE", 0x20B))
    scope = ScopeArtifact(
        [ModuleRecord(0, 512, r"C:\bin\APP.EXE")],
        [
            FunctionRecord(128, 20, 0, "?Run@@YAXXZ"),
            FunctionRecord(160, 16, 0, "_C"),
            FunctionRecord(184, 16, 0, "C"),
        ],
    )
    scope.append_epoch([10, 2, 1])
    scope.write(trace)
    result = CliRunner().invoke(
        app,
        [
            "bolt",
            "order",
            str(trace),
            "--binary",
            str(binary),
            "--format",
            "msvc",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.read_text().splitlines() == ["?Run@@YAXXZ", "_C", "C"]
    result = CliRunner().invoke(
        app,
        [
            "bolt",
            "order",
            str(trace),
            "--binary",
            str(binary),
            "--format",
            "msvc",
            "--strip-leading-underscore",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.read_text().splitlines() == ["?Run@@YAXXZ", "C"]
    with pytest.raises(ValueError, match="ELF"):
        convert(trace, binary, output, 1)


@pytest.mark.skipif(
    sys.platform != "linux" or _telemetry.find_telemetry_library_path() is None,
    reason="requires Linux native perf ingestion",
)
@pytest.mark.parametrize("base", [0, 0x400000])
@pytest.mark.parametrize("lbr", [True, False])
def test_perf_mmap(tmp_path: Path, base: int, lbr: bool) -> None:
    binary, trace, output = (tmp_path / n for n in ("demo", "perf.data", "out"))
    _elf(binary, base)
    load = base or 0x90000000
    path = bytes(binary.resolve()) + b"\0"
    data = struct.pack("<IHHIIQQQ", 1, 2, 40 + len(path), 1, 1, load, 1024, 0) + path
    for time in (100, 10_000_100):
        if lbr:
            data += struct.pack("<IHH5Q", 9, 2, 48, time, 1, load + 143, load + 192, 1)
        else:
            data += struct.pack("<IHH2Q", 9, 2, 24, load + 194, time)
    header = struct.pack("<8s6Q48x", b"PERFILE2", 104, 96, 104, 96, 200, len(data))
    attr = struct.pack("<II16xQ40xQ16x", 0, 80, (2048 if lbr else 1) | 4, 17)
    trace.write_bytes(header + attr + data)
    assert load_profile(trace, binary, 2).epochs == ({2: 1}, {2: 1})
    assert load_profile(trace, binary, 2, mode="frequency").epochs == ({2: 2},)
    for workers in (1, 4):
        assert convert(trace, binary, output, workers) == 1
        assert output.read_bytes() == (
            b"1 local/1 f 1 main 0 2 2\n" if lbr else b"no_lbr\n1 main 0 2\n"
        )


def test_native_first_entry_is_not_image_base(tmp_path: Path) -> None:
    binary, trace, output = (tmp_path / n for n in ("demo", "capture", "out"))
    _elf(binary, 0)
    first = 0x70000000 + 128
    # Native BaseVa points to the first indexed function. The second
    # relocated address minus BaseVa collides with a real link address.
    data = bytearray(binary.read_bytes())
    struct.pack_into("<Q", data, 320 + 32, 256)
    struct.pack_into("<Q", data, 536 + 8, 256)
    binary.write_bytes(data)
    functions = [FunctionRecord(first + delta, 32, 0, "") for delta in (0, 64, 128)]
    scope = ScopeArtifact([ModuleRecord(first, 160, "demo")], functions)
    scope.append_epoch([1, 2, 3])
    scope.write(trace)
    assert convert(trace, binary, output, 1) == 3
    assert output.read_bytes() == b"no_lbr\n1 local/1 0 1\n1 main 0 2\n1 local/2 0 3\n"

    subset = ScopeArtifact(scope.modules, functions[::2])
    subset.append_epoch([1, 3])
    subset.write(trace)
    with pytest.raises(ValueError, match="load bias"):
        convert(trace, binary, output, 1)


def test_recorded_elf_alias(tmp_path: Path) -> None:
    binary, trace, output = (tmp_path / n for n in ("demo", "trace", "out"))
    _elf(binary, 0)
    data = bytearray(binary.read_bytes())
    # Fold the global main into the second local function.
    struct.pack_into("<Q", data, 512 + 3 * 24 + 8, 160)
    binary.write_bytes(data)
    scope = ScopeArtifact(
        [ModuleRecord(0, 1024, "demo")], [FunctionRecord(160, 32, 0, "main")]
    )
    scope.append_epoch([13])
    scope.write(trace)
    assert convert(trace, binary, output, 1) == 1
    assert output.read_bytes() == b"no_lbr\n1 local/2 0 13\n"
    profile = load_profile(trace, binary, 2)
    assert order_symbols(profile, "frequency", "lld", 2) == ["main"]
    assert order_symbols(profile, "temporal-phase", "gold", 2) == [".text.main"]


def test_local_object_consumes_bolt_number(tmp_path: Path) -> None:
    binary = tmp_path / "demo"
    _elf(binary, 0)
    data = bytearray(binary.read_bytes())
    # Replace main with a lower-addressed local object of the same name.
    struct.pack_into("<IBBHQQ", data, 512 + 3 * 24, 1, 1, 0, 1, 96, 8)
    binary.write_bytes(data)
    assert [s.bolt_name for s in read_symbols(binary)] == ["local/2", "local/3"]


@pytest.mark.parametrize("size_first", [True, False])
def test_unknown_size_alias_does_not_extend_range(
    tmp_path: Path, size_first: bool
) -> None:
    binary = tmp_path / "demo"
    _elf(binary, 0)
    data = bytearray(binary.read_bytes())
    for i, size in enumerate((9, 0) if size_first else (0, 9), 1):
        struct.pack_into("<QQ", data, 512 + i * 24 + 8, 128, size)
    binary.write_bytes(data)
    assert [s.size for s in read_symbols(binary)] == [9, 32]


def test_mapping_start_is_not_image_bias(tmp_path: Path) -> None:
    binary, trace, output = (tmp_path / n for n in ("demo", "capture", "out"))
    _elf(binary, 0)
    data = bytearray(binary.read_bytes())
    struct.pack_into("<Q", data, 64 + 16, 0x1000)
    struct.pack_into("<QQ", data, 64 + 32, 0x2000, 0x2000)
    struct.pack_into("<QQQ", data, 320 + 16, 0x1000, 128, 0x2000)
    for i, va in enumerate((0x1100, 0x2100, 0x2200), 1):
        struct.pack_into("<Q", data, 512 + i * 24 + 8, va)
    binary.write_bytes(data)
    # The recorded mapping starts one page above the PIE load bias.
    scope = ScopeArtifact(
        [ModuleRecord(0x70001000, 0x2000, "demo")],
        [FunctionRecord(0x70002100, 32, 0, "local")],
        flags=2,
    )
    scope.append_epoch([3])
    scope.write(trace)
    assert convert(trace, binary, output, 1) == 1
    assert output.read_bytes() == b"no_lbr\n1 local/2 0 3\n"
    scope.flags = 0
    scope.write(trace)
    with pytest.raises(ValueError, match="load bias"):
        convert(trace, binary, output, 1)


def test_module_paths_and_zero_va(tmp_path: Path) -> None:
    binary, trace, output = (tmp_path / n for n in ("demo", "capture", "out"))
    _elf(binary, 0)
    data = bytearray(binary.read_bytes())
    struct.pack_into("<Q", data, 320 + 16, 0)
    struct.pack_into("<Q", data, 320 + 32, 256)
    struct.pack_into("<Q", data, 512 + 3 * 24 + 8, 0)
    binary.write_bytes(data)
    assert read_symbols(binary)[0].va == 0
    scope = ScopeArtifact(
        [ModuleRecord(0, 1024, "/other/demo"), ModuleRecord(0, 1024, str(binary))],
        [FunctionRecord(0, 32, 0, "main"), FunctionRecord(0, 32, 1, "main")],
    )
    scope.append_epoch([5, 8])
    scope.write(trace)
    assert convert(trace, binary, output, 1) == 1
    assert output.read_bytes() == b"no_lbr\n1 main 0 8\n"


def test_native_page_aligned_subset(tmp_path: Path) -> None:
    binary, trace = tmp_path / "demo", tmp_path / "capture"
    _elf(binary, 0)
    data = bytearray(binary.read_bytes())
    struct.pack_into("<Q", data, 64 + 16, 0x1000)
    struct.pack_into("<QQ", data, 64 + 32, 0x2000, 0x2000)
    struct.pack_into("<QQQ", data, 320 + 16, 0x1000, 128, 0x2000)
    for i, va in enumerate((0x1000, 0x2000, 0x2100), 1):
        struct.pack_into("<Q", data, 512 + i * 24 + 8, va)
    binary.write_bytes(data)
    # Only local/2 was indexed. Treating this entry as the executable
    # mapping would silently attribute the hit to local/1.
    scope = ScopeArtifact(
        [ModuleRecord(0x70002000, 16, "demo")],
        [FunctionRecord(0x70002000, 16, 0, "local")],
    )
    scope.append_epoch([1])
    scope.write(trace)
    with pytest.raises(ValueError, match="load bias"):
        load_profile(trace, binary, 1)
