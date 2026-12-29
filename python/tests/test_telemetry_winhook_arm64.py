# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the A64 planner ABI and instruction encodings on every host."""

from __future__ import annotations

import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from struct import pack, unpack_from

import pytest

from perfecthash import _telemetry as native

pytestmark = pytest.mark.skipif(
    native.find_telemetry_library_path() is None,
    reason="PerfectHashTelemetry shared library not found",
)

_ENTRY = 0x140001000
_SLOT = _ENTRY + 0x10000
_FAR = 0x7FFA00000000
_NOP = 0xD503201F


def _words(*instructions: int) -> bytes:
    return pack(f"<{len(instructions)}I", *instructions)


def _jump(target: int) -> bytes:
    return _words(0x58000050, 0xD61F0200) + pack("<Q", target)


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("address", [-4, 2, 1 << 64])
def test_invalid_address(index: int, address: int) -> None:
    addresses = [_ENTRY, _SLOT, _FAR]
    addresses[index] = address
    with pytest.raises(ValueError):
        native.plan_arm64_prologue_hook(_words(_NOP), *addresses)


@pytest.mark.parametrize(
    "pad", [b"", *(_words(0xD503241F + 64 * i) for i in (1, 2, 3))]
)
def test_detour_width_and_landing_pad(pad: bytes) -> None:
    patch = _ENTRY + len(pad)
    reach = 1 << 27
    for delta in (-reach - 4, -reach, reach - 4, reach):
        near = -reach <= delta < reach
        stolen = 4 if near else 16
        prefix = _words(_NOP) * (stolen // 4)
        slot = patch + delta
        plan = native.plan_arm64_prologue_hook(pad + prefix, _ENTRY, slot, _FAR)
        assert plan == native.Arm64ProloguePlan(
            stolen,
            len(pad),
            near,
            native.HOOK_SKIP_NONE,
            prefix + _jump(patch + stolen),
        )
        assert plan.relocated_bytes == stolen + 16
        short = native.plan_arm64_prologue_hook(pad + prefix[:-1], _ENTRY, slot, _FAR)
        assert short.skip_reason == native.HOOK_SKIP_TOO_SMALL
        assert not short.relocated_code


@pytest.mark.parametrize(
    ("opcode", "bits"),
    [
        (0x54000000, 19),  # B.EQ
        (0x54000011, 19),  # BC.NE
        (0x34000002, 19),  # CBZ W2
        (0xB5000003, 19),  # CBNZ X3
        (0x36F80004, 14),  # TBZ W4, #31
        (0xB7000005, 14),  # TBNZ X5, #32
    ],
)
def test_conditional_offsets(opcode: int, bits: int) -> None:
    target = _ENTRY + 64
    code = _words(opcode | 0x200)
    reach = 1 << (bits + 1)
    for delta in (-reach - 4, -reach, reach - 4, reach, 1 << 32):
        pc = target - delta
        plan = native.plan_arm64_prologue_hook(code, _ENTRY, _SLOT, pc)
        assert plan.skip_reason == native.HOOK_SKIP_NONE
        if -reach <= delta < reach:
            immediate = (delta // 4) & ((1 << bits) - 1)
            expected = _words(opcode | immediate << 5)
        else:
            inverse = opcode ^ (1 if opcode >> 24 == 0x54 else 1 << 24)
            jump = (
                _jump(target)
                if delta == 1 << 32
                else _words(0x14000000 | ((delta // 4 - 1) & 0x3FFFFFF))
            )
            expected = _words(inverse | (1 + len(jump) // 4) << 5) + jump
        assert plan.relocated_code.startswith(expected)


def test_far_call_return_address() -> None:
    # At the positive limit a B immediately after ADR would be in range.
    # LR must still point past the complete emitted sequence.
    code = _words(0x94000010)
    target = _ENTRY + 64
    for pc in (target - (1 << 27), _FAR):
        plan = native.plan_arm64_prologue_hook(code, _ENTRY, _SLOT, pc)
        assert plan.skip_reason == native.HOOK_SKIP_NONE
        assert plan.relocated_code[:20] == _words(0x100000BE) + _jump(target)


def test_skip_reasons() -> None:
    for code, reason in (
        (b"", native.HOOK_SKIP_TOO_SMALL),
        (_words(0xD65F03C0), native.HOOK_SKIP_EARLY_RET_OR_TRAP),
        (_words(0xD503233F), native.HOOK_SKIP_UNSUPPORTED_INSN),
        (_words(0xC85F7C20), native.HOOK_SKIP_UNSUPPORTED_INSN),
        (_words(0xD503245F, _NOP, 0x17FFFFFF), native.HOOK_SKIP_INTERIOR_BRANCH),
    ):
        plan = native.plan_arm64_prologue_hook(code, _ENTRY, _SLOT, _FAR)
        assert plan.skip_reason == reason
        assert plan.relocated_bytes == 0


def test_concurrent_relocation() -> None:
    if sysconfig.get_config_var("Py_GIL_DISABLED") and sys._xoptions.get("gil") == "0":
        assert not getattr(sys, "_is_gil_enabled", lambda: True)()

    def relocate(index: int) -> int:
        entry = _ENTRY + index * 4
        code = _words(0x10000007)  # ADR X7, #0
        plan = native.plan_arm64_prologue_hook(code, entry, _SLOT, _FAR)
        assert not plan.skip_reason
        assert plan.relocated_code[16:] == _jump(entry + 4)
        moves = unpack_from("<4I", plan.relocated_code)
        return sum(((word >> 5) & 0xFFFF) << (i * 16) for i, word in enumerate(moves))

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(relocate, range(512))) == [
            _ENTRY + 4 * i for i in range(512)
        ]
