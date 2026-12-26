# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Offline seed search, WASM bank sizing and optional C accelerator parity."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import random
import struct
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "sieve_chm01_seeds.py"


@pytest.fixture(scope="module")
def sieve() -> ModuleType:
    if not SCRIPT_PATH.is_file():
        pytest.skip("Seed search requires the repository scripts")
    spec = importlib.util.spec_from_file_location("sieve_chm01_seeds", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, spec.name, mod)
        spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("count", "sizes"),
    [
        (31016, (33824, 32576)),
        (37209, (39968, 39104)),
        (65536, (70688, 68832)),
        (65537, (69136, 68832)),
    ],
)
def test_bank_sizing(sieve: ModuleType, count: int, sizes: tuple[int, int]) -> None:
    b1, b2 = sizes
    assert sieve.compute_banks(count, "fastrange") == (b2, b2, 0)
    assert sieve.compute_banks(count, "fastrange-skew") == (b1, b2, 0)


@pytest.mark.parametrize("layout", ["fastrange", "bipartite"])
def test_analytic_farey_inverse(sieve: ModuleType, layout: str) -> None:
    # The 12-byte stride has both odd and power-of-two factors. The raw RVA
    # span exceeds the bank size, while the reduced span leaves room for q.
    keys = tuple(0x98000104 + 12 * (i + i // 20) for i in range(950))
    b1, b2, shift = sieve.compute_banks(len(keys), layout)
    span = keys[-1] - keys[0]
    assert span // 12 < b1 < span
    result = sieve.sieve_seeds(keys, "MultiplyShiftRX", layout)
    assert result.method == "analytic-farey-inverse"
    s1, s2, s3, s4, s5 = result.seeds
    assert (s3, s4, s5) == (shift, 0, 0)
    for seed, bank in ((s1, b1), (s2, b2)):
        vertices = {((k * seed) & 0xFFFFFFFF) * bank >> 32 for k in keys}
        assert len(vertices) == len(keys)


def test_compiler_fallback(
    sieve: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = tuple(0x98000101 + 17 * i + i % 5 for i in range(300))
    monkeypatch.setattr(sieve.tempfile, "tempdir", str(tmp_path))
    # A compiler failure and an absent compiler must both use Python.
    monkeypatch.setattr(sieve, "_C_SIEVE_SOURCE", "#error unavailable")
    result = sieve.sieve_seeds(keys, leg_candidates=128, top_legs=24, rng_seed=42)
    assert result.method == "decoupled-1leg-c2-sieve"
    assert result.seeds == (0x6C52C49F, 0xBB5E4BCF, 0x00101F00, 0x36386821, 0xD0E6E661)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(sieve.shutil, "which", lambda _: None)
    assert (
        sieve.sieve_seeds(keys, leg_candidates=128, top_legs=24, rng_seed=42) == result
    )
    s1, s2, s3, s4, s5 = result.seeds
    r1, r2 = (s3 >> 8) & 31, (s3 >> 16) & 31
    assert sieve.is_acyclic_py(keys, 4, 3, s1, s2, r1, r2, s4, s5, 0, 352, 352)


@pytest.fixture(scope="module")
def accelerator(sieve: ModuleType) -> ctypes.CDLL:
    lib: ctypes.CDLL | None = sieve._load_accelerator()
    if lib is None:
        pytest.skip("A working POSIX C compiler is required for accelerator parity")
    return lib


@pytest.mark.parametrize(
    "layout", ["classic", "bipartite", "fastrange", "fastrange-skew"]
)
def test_c_python_parity(
    sieve: ModuleType,
    accelerator: ctypes.CDLL,
    layout: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise both shared pools and the two distinct pools for CacheSkew.
    count, draws = (16000, 4) if layout == "fastrange-skew" else (300, 16)
    rng = random.Random(24)
    keys = tuple(rng.randint(1, 0xFFFFFFFF) for _ in range(count))
    for name in sieve.HASH_IDS:
        monkeypatch.setattr(sieve, "_load_accelerator", lambda: accelerator)
        result = sieve.sieve_seeds(keys, name, layout, draws, 8, 42)
        assert result is not None, name
        monkeypatch.setattr(sieve, "_load_accelerator", lambda: None)
        assert sieve.sieve_seeds(keys, name, layout, draws, 8, 42) == result, name


def test_cli(
    sieve: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "small.keys"
    path.write_bytes(struct.pack("<4I", 0, 4, 8, 12))
    assert sieve.main([str(path), "--hash-function", "MultiplyShiftRX", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["number_of_keys"] == 4
    assert data["method"] == "analytic-farey-inverse"
    assert data["flags"] == 3
    assert len(data["seeds"]) == 5

    assert sieve.main([str(path), "--leg-candidates", "1"]) == 1
    assert "No acyclic seed" in capsys.readouterr().err
    for raw in (b"", b"bad", struct.pack("<2I", 2, 2)):
        path.write_bytes(raw)
        with pytest.raises(SystemExit) as exc:
            sieve.main([str(path)])
        assert exc.value.code == 2
