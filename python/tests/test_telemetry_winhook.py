# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise portable x64 relocation, PE resolution and Windows live hooks."""

from __future__ import annotations

import ctypes as ct
import gc
import os
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from struct import pack, pack_into, unpack_from
from threading import Timer
from unittest.mock import Mock
from uuid import UUID

import pytest

from perfecthash import _telemetry as native

requires_native = pytest.mark.skipif(
    native.find_telemetry_library_path() is None,
    reason="PerfectHashTelemetry shared library not found",
)

_ENTRY = 0x140001000
_NEAR = _ENTRY + 0x20000
_FAR = _ENTRY + (1 << 32)
_NOPS = b"\x90" * 5
_ABSOLUTE_JUMP = bytes.fromhex("ff 25 00 00 00 00")


@pytest.mark.parametrize("subdir", ["bin", "Library/bin", "Scripts"])
def test_windows_binary_discovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, subdir: str
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("perfecthash.discovery.install_prefixes", lambda: (tmp_path,))
    monkeypatch.setattr(
        "perfecthash.discovery.package_native_root", lambda: tmp_path / "_native"
    )
    folder = tmp_path / subdir
    for directory in (folder, tmp_path / "_native" / "bin"):
        directory.mkdir(parents=True, exist_ok=True)
        telemetry = directory / "PerfectHashTelemetry.dll"
        agent = directory / "PerfectHashHookAgent.dll"
        telemetry.touch()
        agent.touch()
        assert native.find_telemetry_library_path() == telemetry
        assert native.find_win_hook_agent_path() == agent


def _assert_body(code: bytes, body: bytes, *, address: int = _NEAR) -> None:
    plan = native.plan_x64_prologue_hook(code, _ENTRY, address)
    assert plan.skip_reason == native.HOOK_SKIP_NONE
    assert not plan.uses_hotpatch_pre_pad
    assert plan.stolen_bytes == len(code)
    resume = _ENTRY + len(code)
    tail = (
        _ABSOLUTE_JUMP + pack("<Q", resume)
        if address == _FAR
        else b"\xe9" + pack("<i", resume - (address + len(body) + 5))
    )
    assert plan.relocated_bytes == len(body) + len(tail)
    assert plan.relocated_code == body + tail


@requires_native
@pytest.mark.parametrize(
    "encoding",
    [
        "41 56 48 83 ec 28",  # push r14, sub rsp, 40
        "48 89 5c 24 08",  # spill to home space
        "0f 29 44 24 10",
        "0f 1f 44 00 00",
        "f3 0f 1e fa 55",  # endbr64, push rbp
        "66 0f 38 00 c1",
        "66 0f 3a 0f c1 09",
        "c5 f8 77 40 53",
        "48 31 c0 31 c9",
        "65 48 8b 04 25 30 00 00 00",  # absolute SIB displacement
        "48 b8 01 02 03 04 05 06 07 08",
    ],
)
def test_unchanged_instructions(encoding: str) -> None:
    code = bytes.fromhex(encoding)
    _assert_body(code, code)
    _assert_body(code, code, address=_FAR)


@requires_native
@pytest.mark.parametrize(
    ("prefix", "immediate"),
    [
        ("48 8b 05", ""),
        ("4c 89 0d", ""),
        ("4c 8d 15", ""),
        ("48 83 3d", "00"),
        ("81 3d", "78 56 34 12"),
        ("48 f7 05", "ff ff ff ff"),
        ("48 03 05", ""),
        ("4c 2b 1d", ""),
        ("0f 10 05", ""),
        ("c5 f8 10 05", ""),
        ("c4 e1 78 10 05", ""),
    ],
)
def test_rip_operands(prefix: str, immediate: str) -> None:
    opcode, suffix = bytes.fromhex(prefix), bytes.fromhex(immediate)
    for displacement in (-0x1000, 0x1234):
        code = opcode + pack("<i", displacement) + suffix
        _assert_body(code, opcode + pack("<i", displacement + _ENTRY - _NEAR) + suffix)
        if prefix == "4c 8d 15":
            # LEA into r10 becomes MOV r10, imm64. REX.R becomes REX.B.
            target = _ENTRY + len(code) + displacement
            _assert_body(code, b"\x49\xba" + pack("<Q", target), address=_FAR)
        else:
            plan = native.plan_x64_prologue_hook(code, _ENTRY, _FAR)
            assert plan.skip_reason == native.HOOK_SKIP_RIP_OUT_OF_RANGE


@requires_native
def test_displacement_boundaries() -> None:
    code = bytes.fromhex("48 8b 05 00 00 00 00")
    for displacement in (-(1 << 31), (1 << 31) - 1):
        plan = native.plan_x64_prologue_hook(code, _ENTRY, _ENTRY - displacement)
        assert plan.skip_reason == native.HOOK_SKIP_NONE
        assert plan.relocated_code[:7] == code[:3] + pack("<i", displacement)
    for displacement in (-(1 << 31) - 1, 1 << 31):
        plan = native.plan_x64_prologue_hook(code, _ENTRY, _ENTRY - displacement)
        assert plan.skip_reason == native.HOOK_SKIP_RIP_OUT_OF_RANGE


@requires_native
@pytest.mark.parametrize("condition", range(16))
def test_conditional_branch_widening(condition: int) -> None:
    short = bytes([0x70 + condition, 0x80])
    long = bytes([0x0F, 0x80 + condition])
    for instruction in (short, long + pack("<i", -128)):
        target = _ENTRY + len(instruction) - 128
        suffix = b"\x90" * max(0, 5 - len(instruction))
        code = instruction + suffix
        near = long + pack("<i", target - (_NEAR + 6))
        far = bytes([0x70 + (condition ^ 1), 14]) + _ABSOLUTE_JUMP + pack("<Q", target)
        _assert_body(code, near + suffix)
        _assert_body(code, far + suffix, address=_FAR)


@requires_native
def test_call_and_jump_widening() -> None:
    for opcode in (0xEB, 0xE9, 0xE8):
        instruction = bytes([opcode]) + (b"\x7f" if opcode == 0xEB else pack("<i", 127))
        target = _ENTRY + len(instruction) + 127
        suffix = _NOPS[len(instruction) :]
        code = instruction + suffix
        near = b"\xe8" if opcode == 0xE8 else b"\xe9"
        far = (
            bytes.fromhex("ff 15 02 00 00 00 eb 08")
            if opcode == 0xE8
            else _ABSOLUTE_JUMP
        )
        _assert_body(code, near + pack("<i", target - (_NEAR + 5)) + suffix)
        _assert_body(code, far + pack("<Q", target) + suffix, address=_FAR)


@requires_native
def test_two_byte_hotpatch() -> None:
    code = bytes.fromhex("66 90 c3")
    for pad in (b"\xcc" * 5, _NOPS, bytes.fromhex("90 cc 90 cc 90")):
        plan = native.plan_x64_prologue_hook(code, _ENTRY, _NEAR, pre_pad=pad)
        assert plan.uses_hotpatch_pre_pad
        assert plan.skip_reason == native.HOOK_SKIP_NONE
        assert plan.stolen_bytes == 2
        assert plan.relocated_code == code[:2] + b"\xe9" + pack(
            "<i", _ENTRY - _NEAR - 5
        )
    for pad in (b"", _NOPS[:4], b"\x00" + _NOPS[:4]):
        plan = native.plan_x64_prologue_hook(code, _ENTRY, _NEAR, pre_pad=pad)
        assert plan.skip_reason == native.HOOK_SKIP_TOO_SMALL
        assert not plan.uses_hotpatch_pre_pad
    plan = native.plan_x64_prologue_hook(
        bytes.fromhex("66 90 75 fd c3"), _ENTRY, _NEAR, pre_pad=_NOPS
    )
    assert plan.skip_reason == native.HOOK_SKIP_INTERIOR_BRANCH


@requires_native
@pytest.mark.parametrize(
    ("encoding", "reason"),
    [
        ("31 c0 c3", native.HOOK_SKIP_TOO_SMALL),
        ("48 8b 05 00 00", native.HOOK_SKIP_TOO_SMALL),
        ("55 c3 90 90 90", native.HOOK_SKIP_EARLY_RET_OR_TRAP),
        ("c2 08 00 90 90", native.HOOK_SKIP_EARLY_RET_OR_TRAP),
        ("90 cc 90 90 90", native.HOOK_SKIP_EARLY_RET_OR_TRAP),
        ("0f 0b 90 90 90", native.HOOK_SKIP_EARLY_RET_OR_TRAP),
        ("ff 25 00 00 00 00", native.HOOK_SKIP_EARLY_RET_OR_TRAP),
        ("62 f1 7c 08 10 c0", native.HOOK_SKIP_UNSUPPORTED_INSN),
        ("75 01 90 90 90", native.HOOK_SKIP_INTERIOR_BRANCH),
        ("90 90 90 90 90 eb fb", native.HOOK_SKIP_INTERIOR_BRANCH),
        ("90 90 90 90 90 0f 85 f6 ff ff ff", native.HOOK_SKIP_INTERIOR_BRANCH),
        ("90 90 90 90 90 e8 f8 ff ff ff", native.HOOK_SKIP_INTERIOR_BRANCH),
    ],
)
def test_rejected_prologues(encoding: str, reason: int) -> None:
    plan = native.plan_x64_prologue_hook(bytes.fromhex(encoding), _ENTRY, _NEAR)
    assert plan.skip_reason == reason
    assert not plan.relocated_code


@requires_native
def test_interior_scan_boundaries() -> None:
    # Offset 0 and the first unpatched byte are valid branch targets.
    for rest in ("75 f9", "75 fe", "c3 75 fa", "eb 02 75 fa"):
        plan = native.plan_x64_prologue_hook(_NOPS + bytes.fromhex(rest), _ENTRY, _NEAR)
        assert plan.skip_reason == native.HOOK_SKIP_NONE
    code = b"\x90" * 62 + bytes.fromhex("75 c1")
    plan = native.plan_x64_prologue_hook(code, _ENTRY, _NEAR)
    assert plan.skip_reason == native.HOOK_SKIP_INTERIOR_BRANCH


@requires_native
def test_concurrent_plans() -> None:
    if sysconfig.get_config_var("Py_GIL_DISABLED") and sys._xoptions.get("gil") == "0":
        assert not getattr(sys, "_is_gil_enabled", lambda: True)()

    def plan(index: int) -> None:
        address = _NEAR + index * 16
        code = b"\x48\x8b\x05" + pack("<i", index)
        _assert_body(
            code, code[:3] + pack("<i", _ENTRY + index - address), address=address
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(plan, range(512)))


@requires_native
@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows has native implementations"
)
def test_non_windows_stubs() -> None:
    assert native.find_win_hook_agent_path() is None
    with pytest.raises(NotImplementedError):
        native.enum_processes()
    with pytest.raises(NotImplementedError):
        native.inspect_pe_debug_info("image.exe")
    with pytest.raises(NotImplementedError):
        native.resolve_module_symbols_win("image.exe", _ENTRY, pdb_path="image.pdb")
    with pytest.raises(NotImplementedError):
        native.start_win_live_hook_capture(1, [(_ENTRY, 8, 0)], agent_path="agent.dll")


def test_capture_config_and_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Mock()
    monkeypatch.setattr(native, "_hook_library", lambda: library)
    library.PhTelemetryStartWinLiveHookCapture.return_value = 0
    configure = library.PhTelemetrySetWinLiveHookConfig
    configure.side_effect = [0, -1, 0]
    stop = library.PhTelemetryStopWinLiveHookCapture
    stop.side_effect = [-4, 0]
    with native.start_win_live_hook_capture(
        1, [(_ENTRY, 8, 0)], agent_path="agent.dll"
    ) as capture:
        capture.set_config(counter_mode=native.WIN_COUNTER_RING_SIMD)
        with pytest.raises(ValueError):
            capture.set_config(counter_mode=3)
        capture.set_config(granularity=native.WIN_GRANULARITY_ENTRY_EXIT)
        assert configure.call_args.args[1:] == (2, 1)
        with pytest.raises(OSError):
            capture.stop()
    capture.stop()
    assert stop.call_count == 2
    with pytest.raises(RuntimeError, match="closed"):
        capture.poll()
    with pytest.raises(RuntimeError, match="closed"):
        capture.set_config(counter_mode=0)
    with pytest.raises(RuntimeError, match="closed"):
        capture.read_durations()


@pytest.mark.parametrize("permanent", [False, True])
def test_capture_finalizer_retry(
    monkeypatch: pytest.MonkeyPatch, permanent: bool
) -> None:
    library = Mock()
    monkeypatch.setattr(native, "_hook_library", lambda: library)
    library.PhTelemetryStartWinLiveHookCapture.return_value = 0
    stop = library.PhTelemetryStopWinLiveHookCapture
    stop.side_effect = [-4, -4, -4] if permanent else [-4, 0]
    capture = native.start_win_live_hook_capture(
        1, [(_ENTRY, 8, 0)], agent_path="agent.dll"
    )
    with (
        pytest.warns(ResourceWarning, match="detach failed")
        if permanent
        else nullcontext()
    ):
        del capture
        gc.collect()
    assert stop.call_count == (3 if permanent else 2)
    assert all(call.args[0] is stop.call_args.args[0] for call in stop.call_args_list)


def test_capture_count_saturation(monkeypatch: pytest.MonkeyPatch) -> None:
    # Independently encode TotalEvents at byte 56 and SaturatedFunctions
    # after TscFrequency, followed by the aligned RegistrationDrops field.
    image = bytes(56) + pack("@Q32xQIQ", 1 << 32, 3_000_000_000, 1, 7)
    assert len(image) <= ct.sizeof(native._WinHookStatus)

    def poll(
        handle: ct.c_void_p,
        status: ct.c_void_p,
        counts: ct.Array[ct.c_uint32],
        count: int,
    ) -> int:
        assert count == 1
        ct.memmove(status, image, len(image))
        counts[0] = (1 << 32) - 1
        return 0

    library = Mock()
    monkeypatch.setattr(native, "_hook_library", lambda: library)
    library.PhTelemetryStartWinLiveHookCapture.return_value = 0
    library.PhTelemetryPollWinLiveHookCapture.side_effect = poll
    library.PhTelemetryStopWinLiveHookCapture.return_value = 0
    with native.start_win_live_hook_capture(
        1, [(_ENTRY, 8, 0)], agent_path="agent.dll"
    ) as capture:
        result = capture.poll()
    assert result.counts == (0xFFFFFFFF,)
    assert result.total_events == 1 << 32 and result.saturated_functions == 1
    assert result.tsc_frequency == 3_000_000_000 and result.registration_drops == 7


def _pe_fixture(*, hybrid: bool) -> bytearray:
    """Construct a PE32+ image with distinct raw offsets and virtual addresses."""
    data = bytearray(0xA00)
    data[:2] = b"MZ"
    pack_into("<I", data, 0x3C, 0x80)
    machine = 0x8664 if hybrid else 0xAA64
    pack_into("<4sHH12xH", data, 0x80, b"PE\0\0", machine, 2, 240)
    optional = 0x98
    pack_into("<H", data, optional, 0x20B)
    pack_into("<Q", data, optional + 24, 0x140000000)
    pack_into("<I", data, optional + 56, 0x3000)
    pack_into("<I", data, optional + 108, 16)
    directories = optional + 112
    sections = optional + 240
    pack_into(
        "<8sIIII12xI", data, sections, b".text", 512, 0x1000, 512, 512, 0x60000020
    )
    pack_into(
        "<8sIIII12xI",
        data,
        sections + 40,
        b".rdata",
        1536,
        0x2000,
        1536,
        1024,
        0x40000040,
    )
    if hybrid:
        pack_into("<II", data, directories + 10 * 8, 0x2000, 208)
        pack_into("<I", data, 0x400, 208)
        pack_into("<Q", data, 0x400 + 200, 0x140002100)
        pack_into("<III52xII", data, 0x500, 2, 0x2180, 4, 0x2200, 56)
        # Native, x64, EC, then a spurious entry in a non-executable section.
        for i, rva in enumerate((0x1000, 0x1042, 0x1081, 0x2001)):
            pack_into("<II", data, 0x580 + i * 8, rva, 64)
        # An x64 export thunk with its own unwind record redirects to EC.
        pack_into("<I", data, 0x510, 0x2290)
        pack_into("<I", data, 0x534, 1)
        pack_into("<II", data, 0x690, 0x1040, 0x1080)
        pack_into("<II", data, directories + 3 * 8, 0x2400, 12)
        pack_into("<III", data, 0x800, 0x1040, 0x104E, 0x2250)
    else:
        pack_into("<II", data, directories + 3 * 8, 0x2200, 56)

    # Both packed flags, a range crossing a map boundary, x64 code,
    # an unpacked function, a gap and a non-executable section.
    records = (
        (0x1000, 20 | 1),
        (0x1020, 16 | 2),
        (0x103C, 8 | 1),
        (0x1040, 16 | 1),
        (0x1080, 0x2280),
        (0x10C0, 16 | 1),
        (0x2000, 16 | 1),
    )
    for i, (rva, word) in enumerate(records):
        pack_into("<II", data, 0x600 + i * 8, rva, word)
    pack_into("<I", data, 0x680, 6 | (1 << 20))
    pack_into("<II", data, directories, 0x2300, 128)
    pack_into("<5I", data, 0x700 + 20, 4, 3, 0x2340, 0x2350, 0x235C)
    pack_into("<4I", data, 0x740, 0x1000, 0x1040, 0x1080, 0x1098)
    pack_into("<3I3H", data, 0x750, 0x2368, 0x236E, 0x2373, 0, 1, 2)
    pack_into("<17s", data, 0x768, b"Alpha\0Beta\0Gamma\0")
    return data


@requires_native
@pytest.mark.skipif(sys.platform != "win32", reason="Windows PE reader")
@pytest.mark.parametrize("hybrid", [False, True])
def test_arm64_pe_ranges(tmp_path: Path, hybrid: bool) -> None:
    image = tmp_path / "ranges.exe"
    image.write_bytes(_pe_fixture(hybrid=hybrid))
    info = native.inspect_pe_debug_info(image)
    assert info.target_arch == 2 and info.pdata_count == 7 and info.export_count == 4
    resolved = native.resolve_module_symbols_win(image, _ENTRY)
    expected = {
        0x1000: (20, "Alpha"),
        0x1020: (16, ""),
        0x1080: (24, "Gamma"),
        0x1098: (0, ""),
    }
    if not hybrid:
        expected.update({0x103C: (8, ""), 0x1040: (16, "Beta"), 0x10C0: (16, "")})
    assert {s.rva: (s.byte_size, s.symbol_name) for s in resolved.symbols} == expected


@requires_native
@pytest.mark.skipif(sys.platform != "win32", reason="Windows PE reader")
def test_mixed_hybrid_unwind_table(tmp_path: Path) -> None:
    data = _pe_fixture(hybrid=True)
    # Replace the export thunk with a native x64 implementation.
    pack_into("<I", data, 0x534, 0)
    image = tmp_path / "mixed.exe"
    image.write_bytes(data)
    info = native.inspect_pe_debug_info(image)
    result = native.resolve_module_symbols_win(image, _ENTRY)
    if sysconfig.get_platform() == "win-amd64":
        assert info.target_arch == 1 and info.pdata_count == 1
        assert result.symbols == (native.ResolvedSymbol(0x1040, 14, "Beta"),)
    else:
        assert info.target_arch == 2 and info.pdata_count == 7
        assert all(symbol.rva != 0x1040 for symbol in result.symbols)


@requires_native
@pytest.mark.skipif(sys.platform != "win32", reason="Windows PE reader")
@pytest.mark.parametrize(
    ("offset", "value"),
    [
        (0x400 + 200, 0),  # metadata VA below preferred image base
        (0x500, 1),  # wrong version
        (0x508, 0x20000001),  # overflowing code map extent
        (0x540, 0x25FC),  # truncated extra unwind table
        (0x544, 57),  # partial unwind record
        (0x588, 0x1022),  # overlapping code ranges
    ],
)
def test_invalid_hybrid_metadata(tmp_path: Path, offset: int, value: int) -> None:
    data = _pe_fixture(hybrid=True)
    pack_into("<I", data, offset, value)
    image = tmp_path / "invalid.exe"
    image.write_bytes(data)
    with pytest.raises(ValueError, match="invalid image"):
        native.inspect_pe_debug_info(image)


def _check_symbols(
    image: Path,
    base: int,
    arch: int,
    throwers: tuple[int, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = native.inspect_pe_debug_info(image)
    assert info.target_arch == arch and info.size_of_image > 0
    assert info.pdata_count > 0 and info.export_count >= 2
    assert info.codeview_guid == UUID(info.codeview_guid).hex.upper()
    assert info.build_id == info.codeview_guid + str(info.codeview_age)
    assert Path(info.embedded_pdb_path).name == image.with_suffix(".pdb").name

    resolve = native.resolve_module_symbols_win
    auto = resolve(image, base)
    assert auto.pdb_status == native.PDB_STATUS_MATCHED
    pdb = image.with_suffix(".pdb")
    assert pdb.samefile(auto.resolved_pdb_path)
    assert any("?PhPrivateSymbol@" in s.symbol_name for s in auto.symbols)
    rvas = [s.rva for s in auto.symbols]
    assert rvas == sorted(set(rvas)) and rvas[-1] < info.size_of_image

    missing = resolve(image, base, pdb_path=tmp_path / "missing.pdb")
    assert missing.pdb_status == native.PDB_STATUS_MISSING
    assert not missing.resolved_pdb_path
    # ARM64EC exports may point at x64 entry thunks. Require native unwind
    # ranges and PDB names at the actual target addresses in both builds.
    sizes = {s.rva: s.byte_size for s in missing.symbols}
    names = {s.rva: s.symbol_name for s in auto.symbols}
    for va, name in zip(throwers, ("PhThrowOuter", "PhThrowInner"), strict=True):
        assert sizes[va - base] > 0 and name in names[va - base]
    if arch == 1:
        exports = {s.symbol_name: s.byte_size for s in missing.symbols}
        assert exports["PhThrowOuter"] > 0 and exports["PhThrowInner"] > 0

    renamed = tmp_path / "renommé.pdb"
    shutil.copyfile(pdb, renamed)
    for force in (False, True):
        result = resolve(image, base, pdb_path=renamed, force_load=force)
        assert result.pdb_status == native.PDB_STATUS_MATCHED
        assert renamed.samefile(result.resolved_pdb_path)
        assert result.symbols == auto.symbols

    # Vary each part of the identity independently in a never-executed copy.
    original = image.read_bytes()
    guid = UUID(info.codeview_guid).bytes_le
    rsds = original.index(b"RSDS" + guid + pack("<I", info.codeview_age))
    copy = tmp_path / "module.exe"
    for offset in (4, 20):
        changed = bytearray(original)
        changed[rsds + offset] ^= 1
        copy.write_bytes(changed)
        rejected = resolve(copy, base, pdb_path=renamed)
        assert rejected.pdb_status == native.PDB_STATUS_MISMATCH
        assert rejected.symbols == missing.symbols
        forced = resolve(copy, base, pdb_path=renamed, force_load=True)
        assert forced.pdb_status == native.PDB_STATUS_FORCED
        assert renamed.samefile(forced.resolved_pdb_path)
        assert forced.symbols == auto.symbols

    # Mask the embedded directory to exercise local and configured search.
    embedded = info.embedded_pdb_path.encode()
    leaf = pdb.name.encode()
    start = rsds + 24
    assert original[start : start + len(embedded)] == embedded

    def redirect(path: bytes) -> None:
        assert len(path) <= len(embedded)
        copy.write_bytes(
            original[:start]
            + path.ljust(len(embedded), b"\0")
            + original[start + len(embedded) :]
        )

    monkeypatch.chdir(tmp_path.parent)
    redirect(b"\xff.pdb")
    assert not native.inspect_pe_debug_info(copy).embedded_pdb_path
    assert resolve(copy, base) == missing

    # A malformed directory still allows a valid basename beside the PE.
    redirect(b"\xff\\local.pdb")
    beside = renamed.rename(tmp_path / "local.pdb")
    assert native.inspect_pe_debug_info(copy).embedded_pdb_path == beside.name
    assert beside.samefile(resolve(copy, base).resolved_pdb_path)

    redirect(leaf)
    beside = beside.rename(tmp_path / pdb.name)
    assert beside.samefile(resolve(copy, base).resolved_pdb_path)
    symbols = tmp_path / "symbols"
    symbols.mkdir()
    moved = beside.rename(symbols / pdb.name)
    for variable in ("PERFECTHASH_SYMBOL_PATH", "_NT_SYMBOL_PATH"):
        with monkeypatch.context() as local:
            local.delenv("PERFECTHASH_SYMBOL_PATH", raising=False)
            local.delenv("_NT_SYMBOL_PATH", raising=False)
            local.setenv(variable, str(symbols))
            assert moved.samefile(resolve(copy, base).resolved_pdb_path)


def _exercise_live_modes(
    capture: native.WinLiveHookCapture, request: Callable[[str], str], arch: int
) -> None:
    modes = (
        native.WIN_COUNTER_INTERLOCKED,
        native.WIN_COUNTER_TEB_STRIPED,
        native.WIN_COUNTER_RING_SIMD,
    )
    policy = request("cet")
    assert policy in ("0", "1")
    cet = policy == "1"
    assert request("landing") == "patched"
    once = (1, 1, 1, 0, 0, 0, 0)
    for index, mode in enumerate(modes, start=1):
        capture.set_config(counter_mode=mode)
        assert request("once") == "ok"
        status = capture.poll()
        # CET can exclude a throw helper whose prefix contains a direct CALL.
        skipped = status.skipped_counts[native.HOOK_SKIP_UNSUPPORTED_INSN] if cet else 0
        assert (
            status.candidate_functions == 7 and status.hooked_functions == 6 - skipped
        ), status
        if arch == 2:
            assert status.skipped_counts[native.HOOK_SKIP_EARLY_RET_OR_TRAP] == 1
        else:
            assert status.hotpatched_functions >= 1
            assert status.skipped_counts[native.HOOK_SKIP_TOO_SMALL] == 1
        assert status.counter_mode == mode and status.granularity == 0
        assert status.counts == once
        assert status.total_events == index * 3 and status.ring_drops == 0
        assert not capture.read_durations()

    # Keep all eight threads running through the mode transitions. Rotate
    # sample order and report drops so high producer rates are interpretable.
    rates: dict[int, list[int]] = {mode: [] for mode in modes}
    start = capture.poll()
    assert request("run") == "ok"
    for shift in range(len(modes)):
        for mode in modes[shift:] + modes[:shift]:
            capture.set_config(counter_mode=mode)
            before = capture.poll()
            rate = int(request("sample"))
            status = capture.poll()
            assert rate > 0 and status.counter_mode == mode
            assert min(status.counts[:3]) > 0 and not any(status.counts[3:])
            assert not status.saturated_functions and not status.registration_drops
            assert status.total_events - before.total_events == sum(status.counts)
            drained = status.events_drained - before.events_drained
            assert 0 <= drained <= sum(status.counts)
            if mode == native.WIN_COUNTER_RING_SIMD:
                assert status.active_threads_rings >= 8 and drained > 0
            rates[mode].append(rate)
            print(
                f"mode={mode} iterations/s={rate} events={sum(status.counts)}"
                f" drained={drained} drops={status.ring_drops - before.ring_drops}"
                f" last_drain_ns={status.last_drain_duration_ns}"
            )
    assert request("pause") == "ok"
    iterations = int(request("total"))
    end = capture.poll()
    recorded = end.total_events - start.total_events
    dropped = end.ring_drops - start.ring_drops
    print(f"iterations={iterations} recorded={recorded} drops={dropped}")
    assert recorded + dropped == 3 * iterations
    assert not capture.read_durations()

    baseline = median(rates[native.WIN_COUNTER_INTERLOCKED])
    for mode, samples in rates.items():
        print(
            f"mode={mode} median={median(samples)} ratio={median(samples)/baseline:.3f}"
        )

    # Force rapid epoch switches with ring producers writing on both
    # sides. Drained must always describe exactly the retired window.
    capture.set_config(counter_mode=native.WIN_COUNTER_RING_SIMD)
    previous = capture.poll()
    assert request("run") == "ok"
    for _ in range(32):
        current = capture.poll()
        assert current.events_drained - previous.events_drained == sum(current.counts)
        previous = current
    assert request("pause") == "ok"
    end = capture.poll()
    assert end.events_drained - previous.events_drained == sum(end.counts)

    # Fresh workers cross a live granularity change. Every iteration must
    # yield one count per hook, including entries between poll and toggle.
    capture.set_config(counter_mode=native.WIN_COUNTER_INTERLOCKED)
    assert request("run") == "ok"
    assert int(request("sample")) > 0
    untimed = capture.poll()
    assert min(untimed.counts[:3]) > 0 and not capture.read_durations()
    if cet:
        with pytest.raises(NotImplementedError):
            capture.set_config(granularity=native.WIN_GRANULARITY_ENTRY_EXIT)
    else:
        capture.set_config(granularity=native.WIN_GRANULARITY_ENTRY_EXIT)
    assert int(request("sample")) > 0
    assert request("pause") == "ok"
    iterations = int(request("total"))
    status = capture.poll()
    assert status.ring_drops == end.ring_drops
    assert status.total_events - end.total_events == 3 * iterations
    for index, hits in enumerate(once):
        assert untimed.counts[index] + status.counts[index] == hits * iterations
    assert status.granularity == (
        native.WIN_GRANULARITY_ENTRY_ONLY if cet else native.WIN_GRANULARITY_ENTRY_EXIT
    )
    assert status.qpc_frequency > 0 and status.tsc_frequency > 0
    durations = capture.read_durations()
    assert set(durations) == (set() if cet else {0, 1, 2})
    for ordinal, stat in durations.items():
        assert 0 < stat.call_count <= status.counts[ordinal] < iterations
        assert 0 < stat.max_ns <= stat.total_ns

    throw_ns = int(request("throw-ns"))
    assert throw_ns > 0
    print(f"{throw_ns} ns per throw/catch with active hooks")
    thrown = capture.poll().counts
    assert not any(thrown[:4]) and not thrown[6]
    assert set(thrown[4:6]) <= {0, 128}
    assert sum(thrown[4:6]) == 128 * (2 - skipped)
    assert capture.read_durations() == durations
    assert request("once") == "ok"
    assert capture.poll().counts == once
    after = capture.read_durations()
    assert after.keys() == durations.keys()
    for ordinal, stat in after.items():
        assert stat.call_count == durations[ordinal].call_count + 1

    # Concurrent callers must retire each count exactly once. Disabling
    # exit timing preserves the cumulative duration snapshot.
    capture.set_config(granularity=native.WIN_GRANULARITY_ENTRY_ONLY)
    assert request("once") == "ok"
    with ThreadPoolExecutor(max_workers=4) as pool:
        windows = list(pool.map(lambda _: capture.poll(), range(16)))
    assert (
        tuple(sum(row) for row in zip(*(w.counts for w in windows), strict=True))
        == once
    )
    assert capture.read_durations() == after
    if not cet:
        capture.set_config(granularity=native.WIN_GRANULARITY_ENTRY_EXIT)

    # The held thread returns only after the DLL is gone. When timing is
    # enabled, detach must restore its live return slot as well.
    assert request("hold") == "held"
    assert capture.poll().counts[6] == 1
    assert request("run") == "ok"
    assert int(request("sample")) > 0
    capture.stop()
    assert request("release") == "released"
    assert request("pause") == "ok"
    assert request("landing") == "original"
    assert request("throw") == "caught"
    assert request("once") == "ok"


@pytest.mark.skipif(
    sysconfig.get_platform() != "win-arm64"
    or not os.environ.get("PERFECTHASH_WIN_HOOK_TARGET_X64"),
    reason="set PERFECTHASH_WIN_HOOK_TARGET_X64 to the x64 fixture on Windows ARM64",
)
def test_emulated_x64_process() -> None:
    # Some systems report UserEnabled for both EC and emulated x64 processes.
    target = Path(os.environ["PERFECTHASH_WIN_HOOK_TARGET_X64"]).resolve(strict=True)
    assert native.inspect_pe_debug_info(target).target_arch == 1
    with subprocess.Popen(
        [str(target)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as child:
        watchdog = Timer(30, child.kill)
        watchdog.start()
        try:
            assert child.stdout is not None
            assert len(child.stdout.readline().split()) == 15
            process = next(p for p in native.enum_processes() if p.pid == child.pid)
            assert target.samefile(process.executable_path)
            assert process.target_arch == 1 and not process.is_attachable
            assert child.communicate("quit\n")[0].strip() == "bye"
            assert child.returncode == 0
        finally:
            watchdog.cancel()
            watchdog.join()
            if child.poll() is None:
                child.kill()


def _ec_export_thunk(data: bytes) -> int | None:
    """Locate the first EC fixture export independently of the native resolver."""
    nt = unpack_from("<I", data, 60)[0]
    machine, count, optional_size = unpack_from("<HH12xH", data, nt + 4)
    if machine == 0xAA64:
        return None
    assert machine == 0x8664
    optional = nt + 24

    def raw(rva: int) -> int:
        for i in range(count):
            section = optional + optional_size + 40 * i
            va, size, offset = unpack_from("<III", data, section + 12)
            if va <= rva < va + size:
                return int(offset + rva - va)
        raise AssertionError(f"unmapped fixture RVA {rva:#x}")

    directories = optional + 112
    exports = raw(unpack_from("<I", data, directories)[0])
    functions = raw(unpack_from("<I", data, exports + 28)[0])
    thunk = int(unpack_from("<I", data, functions)[0])
    # Check the actual code range so no linker-specific address is assumed.
    base = unpack_from("<Q", data, optional + 24)[0]
    config = raw(unpack_from("<I", data, directories + 10 * 8)[0])
    metadata = raw(unpack_from("<Q", data, config + 200)[0] - base)
    version, ranges, length = unpack_from("<III", data, metadata)
    assert version == 2
    for i in range(length):
        start, size = unpack_from("<II", data, raw(ranges) + i * 8)
        if start & 3 == 2 and 0 <= thunk - (start & ~3) <= size - 14:
            return thunk
    raise AssertionError(f"expected an x64 export thunk at {thunk:#x}")


@pytest.mark.skipif(
    sys.platform != "win32" or not os.environ.get("PERFECTHASH_WIN_HOOK_TARGET"),
    reason="set PERFECTHASH_WIN_HOOK_TARGET to the Windows fixture executable",
)
def test_windows_live_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if sysconfig.get_config_var("Py_GIL_DISABLED") and sys._xoptions.get("gil") == "0":
        assert not getattr(sys, "_is_gil_enabled", lambda: True)()
    target = Path(os.environ["PERFECTHASH_WIN_HOOK_TARGET"]).resolve(strict=True)
    with subprocess.Popen(
        [str(target)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="ascii",
    ) as child:
        # Bound both pipe reads and native waits if the target stalls.
        watchdog = Timer(120, child.kill)
        watchdog.start()
        try:
            assert child.stdout is not None
            header = child.stdout.readline().split()
            assert len(header) == 15
            base = int(header[0], 16)
            functions = [
                (int(header[2 * i + 1], 16), int(header[2 * i + 2]), i)
                for i in range(7)
            ]

            def request(command: str) -> str:
                assert child.stdin is not None and child.stdout is not None
                child.stdin.write(command + "\n")
                child.stdin.flush()
                reply = child.stdout.readline().strip()
                assert reply, (command, child.poll())
                return reply

            process = next(p for p in native.enum_processes() if p.pid == child.pid)
            assert process.parent_pid == os.getpid() and process.is_attachable
            arch = 2 if sysconfig.get_platform() == "win-arm64" else 1
            assert process.target_arch == arch and target.samefile(
                process.executable_path
            )
            throwers = (functions[4][0], functions[5][0])
            with monkeypatch.context() as local:
                _check_symbols(target, base, arch, throwers, tmp_path, local)
            with native.start_win_live_hook_capture(child.pid, functions) as capture:
                _exercise_live_modes(capture, request, arch)
            # A fresh attach verifies agent unload and prologue restoration.
            with native.start_win_live_hook_capture(child.pid, functions) as second:
                assert request("once") == "ok"
                assert second.poll().counts == (1, 1, 1, 0, 0, 0, 0)
            # Bypass symbol resolution with an explicit x64 RVA. Reject only
            # the thunk, even when it precedes the valid A64 entry.
            thunk = _ec_export_thunk(target.read_bytes()) if arch == 2 else None
            if thunk is not None:
                mixed = [(base + thunk, 14, 1), functions[0]]
                with native.start_win_live_hook_capture(child.pid, mixed) as capture:
                    assert request("once") == "ok"
                    status = capture.poll()
                    assert status.hooked_functions == 1 and status.counts == (1, 0)
                    assert status.skipped_counts[native.HOOK_SKIP_UNSUPPORTED_INSN] == 1
            assert request("quit") == "bye"
            assert child.wait(timeout=10) == 0
        finally:
            watchdog.cancel()
            watchdog.join()
            if child.poll() is None:
                child.kill()
