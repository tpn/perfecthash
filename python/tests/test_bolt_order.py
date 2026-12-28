# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Deterministic phase clustering, linker syntax and an actual ELF relink."""

from __future__ import annotations

import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from perfecthash.bolt.elf_symbols import Symbol, read_symbols
from perfecthash.bolt.order import order_symbols
from perfecthash.bolt.profiles import Profile


def _profile(names: str, *rows: dict[int, int], edges: bytes = b"") -> Profile:
    symbols = tuple(Symbol(name, i * 64, 32, name) for i, name in enumerate(names))
    return Profile(symbols, rows, edges)


@pytest.mark.parametrize("workers", [1, 2, 16])
def test_recurring_phase_and_cold_code(workers: int) -> None:
    profile = _profile(
        "SABCDE",
        {},
        {0: 1},
        {1: 100, 3: 10},
        {2: 80, 4: 70},
        {1: 80, 3: 20},
    )
    assert order_symbols(profile, "temporal-phase", "lld", workers) == list("SACBD")
    assert order_symbols(profile, "frequency", "lld", workers) == list("ABDCS")


def test_recurring_phase_with_background_hits() -> None:
    profile = _profile("AB", {0: 100, 1: 1}, {0: 1, 1: 100}, {}, {0: 200, 1: 2})
    assert order_symbols(profile, "temporal-phase", "lld", 2) == ["A", "B"]


def test_startup_and_center_of_mass() -> None:
    profile = _profile("ABC", {0: 20, 2: 1}, {0: 20})
    assert order_symbols(profile, "temporal-phase", "lld", 4) == ["C", "A"]
    profile = _profile("ABC", {0: 1}, {1: 3, 2: 5}, {1: 5, 2: 3})
    assert order_symbols(profile, "temporal-phase", "lld", 4) == list("ACB")


def test_coactivation_and_lbr_chains() -> None:
    profile = _profile("ABC", {0: 10}, {0: 20, 1: 1}, {0: 50, 2: 1})
    assert order_symbols(profile, "temporal-phase", "lld", 2) == list("ACB")
    edges = b"".join(
        struct.pack("@IIIIQQ", a, 0, b, 0, count, 0)
        for a, b, count in [(0, 2, 5), (2, 0, 7), (0, 1, 10), (0, 3, 50)]
    )
    profile = _profile("ABCD", {0: 99, 1: 50, 2: 30}, {3: 1000}, edges=edges)
    assert order_symbols(profile, "temporal-phase", "lld", 3) == list("ACBD")


def test_linker_syntax() -> None:
    names = ["_C", "?Decorated@@YAXXZ", "@Fast@4", "__special", "C", "_C"]
    profile = Profile(
        tuple(Symbol(n, i * 16, 16, n) for i, n in enumerate(names)),
        (dict.fromkeys(range(len(names)), 1),),
        b"",
    )
    assert order_symbols(profile, "frequency", "lld", 1) == names[:-1]
    assert order_symbols(profile, "frequency", "msvc", 1) == names[:-1]
    assert order_symbols(
        profile, "frequency", "msvc", 1, strip_leading_underscore=True
    ) == ["C", *names[1:-2]]
    with pytest.raises(ValueError, match="requires --format msvc"):
        order_symbols(profile, "frequency", "lld", 1, strip_leading_underscore=True)
    assert order_symbols(profile, "frequency", "gold", 1) == [
        ".text." + n for n in names[:-1]
    ]
    with pytest.raises(ValueError, match="invalid order"):
        order_symbols(_profile("\n", {0: 1}), "frequency", "lld", 1)
    with pytest.raises(ValueError, match="no active"):
        order_symbols(_profile("A", {}, {0: 0}), "temporal-phase", "lld", 1)


@pytest.mark.skipif(sys.platform != "linux", reason="ELF64 linker")
def test_lld_relink(tmp_path: Path) -> None:
    cc, linker = shutil.which("cc"), shutil.which("ld.lld")
    if not cc or not linker:
        pytest.skip("requires cc and ld.lld")
    obj = tmp_path / "program.o"
    binary = tmp_path / "program"
    order = tmp_path / "layout"
    subprocess.run(
        [cc, "-ffunction-sections", "-x", "c", "-c", "-", "-o", obj],
        input="".join(
            f"int\n{name}(void)\n{{\n    return {i};\n}}\n"
            for i, name in enumerate("ABCD")
        ),
        text=True,
        check=True,
    )
    profile = _profile("ABCD", {2: 1}, {0: 1, 3: 9})
    lines = order_symbols(profile, "temporal-phase", "lld", 2)
    order.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(
        [linker, "-e", "C", f"--symbol-ordering-file={order}", obj, "-o", binary],
        check=True,
    )
    assert [s.name for s in read_symbols(binary)] == list("CDAB")
