# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise x64 relocation as byte transformations on every host."""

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
from struct import pack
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


def _check_symbols(
    image: Path, base: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = native.inspect_pe_debug_info(image)
    assert info.target_arch == 1 and info.size_of_image > 0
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
    capture: native.WinLiveHookCapture, request: Callable[[str], str]
) -> None:
    modes = (
        native.WIN_COUNTER_INTERLOCKED,
        native.WIN_COUNTER_TEB_STRIPED,
        native.WIN_COUNTER_RING_SIMD,
    )
    policy = request("cet")
    assert policy in ("0", "1")
    cet = policy == "1"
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

    assert request("throw") == "caught"
    thrown = capture.poll().counts
    assert not any(thrown[:4]) and not thrown[6]
    assert max(thrown[4:6]) <= 1 and sum(thrown[4:6]) == 2 - skipped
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
    assert request("once") == "ok"


@pytest.mark.skipif(
    sys.platform != "win32" or not os.environ.get("PERFECTHASH_WIN_HOOK_TARGET"),
    reason="set PERFECTHASH_WIN_HOOK_TARGET to the Windows x64 fixture executable",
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
            assert process.target_arch == 1 and target.samefile(process.executable_path)
            with monkeypatch.context() as local:
                _check_symbols(target, base, tmp_path, local)
            with native.start_win_live_hook_capture(child.pid, functions) as capture:
                _exercise_live_modes(capture, request)
            # A fresh attach verifies agent unload and prologue restoration.
            with native.start_win_live_hook_capture(child.pid, functions) as second:
                assert request("once") == "ok"
                assert second.poll().counts == (1, 1, 1, 0, 0, 0, 0)
            assert request("quit") == "bye"
            assert child.wait(timeout=10) == 0
        finally:
            watchdog.cancel()
            watchdog.join()
            if child.poll() is None:
                child.kill()
