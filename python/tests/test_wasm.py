# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Tests for PerfectHash WebAssembly (.phwasm1) bundle packing, inspection, and CLI."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from perfecthash import wasm
from perfecthash.cli import main as cli_main
from perfecthash.hash_functions import GoodHashFunction
from perfecthash.wasm import (
    _solve_chm01_pure_python,
    default_wasm_max_solve_attempts,
    inspect_wasm_bundle,
    load_keys_file,
    pack_wasm_bundle,
    pack_wasm_bundle_from_cpp_header,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HOLOGRAM_KEYS = REPO_ROOT / "keys" / "HologramWorld-31016.keys"
CORE_WASM = Path(wasm.__file__).resolve().parent / "_wasm" / "perfecthash-core.wasm"

GUIDE_CORE = REPO_ROOT / "docs/guide/assets/wasm/perfecthash-core.wasm"


@pytest.fixture(params=["package", "guide"] if GUIDE_CORE.is_file() else ["package"])
def solver_core(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    # After a guide build, exercise the module Hatch selects for the wheel
    # as well as the one that a clean checkout ships.
    if request.param == "guide":
        monkeypatch.setenv("PH_WASM_CORE_PATH", str(GUIDE_CORE))
    else:
        monkeypatch.delenv("PH_WASM_CORE_PATH", raising=False)


def _find_node() -> str | None:
    found = shutil.which("node")
    if found:
        return found
    candidate = Path.home() / "miniforge3" / "bin" / "node"
    if candidate.is_file():
        return str(candidate)
    return None


def _verify_bundle_in_wasm(bundle_path: Path, keys_bin_path: Path, count: int) -> None:
    node = _find_node()
    if not node or not CORE_WASM.is_file():
        pytest.skip("Node or perfecthash-core.wasm not present for wire verification")
    js = """
    import fs from "node:fs";
    const [corePath, bundlePath, keysPath, nStr] = process.argv.slice(1);
    const n = Number(nStr);
    const inst = new WebAssembly.Instance(
      new WebAssembly.Module(fs.readFileSync(corePath))
    );
    const E = inst.exports, mem = E.memory;
    if (E.PhWasmGetAbiVersion() !== 1) process.exit(4);
    const b = fs.readFileSync(bundlePath);
    const k = fs.readFileSync(keysPath);
    const bPtr = E.PhWasmAlloc(b.length, 16);
    new Uint8Array(mem.buffer, bPtr, b.length).set(b);
    const kPtr = E.PhWasmAlloc(k.length, 16);
    new Uint8Array(mem.buffer, kPtr, k.length).set(k);
    const outPtr = E.PhWasmAlloc(8, 8);
    if (E.PhWasmLoadBundle(bPtr, b.length, outPtr, 0) !== 0) process.exit(2);
    const desc = new DataView(mem.buffer).getUint32(outPtr, true);
    if (E.PhWasmVerifyTable(desc, kPtr, n) !== 0) process.exit(3);
    """
    subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            js,
            str(CORE_WASM),
            str(bundle_path),
            str(keys_bin_path),
            str(count),
        ],
        check=True,
    )


@pytest.mark.parametrize(
    ("algorithm", "count"), [(1, 2), (1, 0x40000001), (2, 65), (2, (1 << 26) + 1)]
)
def test_reject_impossible_keyless_bundle(
    tmp_path: Path, algorithm: int, count: int, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "tiny.phwasm1"
    output = tmp_path / "copy.phwasm1"
    if algorithm == 1:
        # Two one-element FastRange banks can hold only a single edge.
        bundle = bytearray(144)
        fields = [0x31574850, 1, 1, 5, 3, 4, 4, 4, count, 2, 1, 1, 0, 0xFFFFFFFF]
        struct.pack_into("<14I", bundle, 0, *fields)
    else:
        # Exceed one bucket's capacity, or only the global solver limit.
        buckets = 1 if count == 65 else (count + 63) // 64
        bundle = bytearray(136 + (buckets + 7) // 8 * 8)
        fields = [0x31574850, 1, 2, 0, 0, 4, 4, 0, count, buckets]
        struct.pack_into("<10I", bundle, 0, *fields)
        struct.pack_into("<3I", bundle, 96, 1, buckets, count)
    struct.pack_into("<I", bundle, 128, len(bundle) - 136)
    path.write_bytes(bundle)
    with pytest.raises(ValueError, match="table geometry"):
        inspect_wasm_bundle(bundle)
    with pytest.raises(ValueError, match="table geometry"):
        pack_wasm_bundle(path)
    for args in (["inspect", str(path)], ["pack", str(path), "-o", str(output)]):
        assert cli_main(["wasm", *args]) == 2
        assert "table geometry" in capsys.readouterr().err
    assert not output.exists()


def test_pure_python_chm01_packer_wire_parity(tmp_path: Path) -> None:
    keys = [((i + 1) * 0x9E3779B1) & 0xFFFFFFFF for i in range(1024)]
    bundle = _solve_chm01_pure_python(
        keys,
        hash_id=5,
        flags=3,
        max_attempts=128,
        rng_seed=42,
        include_keys=True,
    )
    meta = inspect_wasm_bundle(bundle)
    assert meta.algorithm_name == "Chm01"
    assert meta.hash_function_name == "XorShiftMultiplyRX"
    assert meta.using_fast_range is True
    assert meta.using_assigned16 is True
    assert meta.has_embedded_keys is True
    assert meta.number_of_keys == 1024

    b_file = tmp_path / "pure.phwasm"
    k_file = tmp_path / "keys.bin"
    b_file.write_bytes(bundle)
    k_file.write_bytes(struct.pack(f"<{len(keys)}I", *keys))
    _verify_bundle_in_wasm(b_file, k_file, len(keys))


def test_pack_cpp_header_only_roundtrip(tmp_path: Path) -> None:
    hpp = tmp_path / "Sample_CppHeaderOnly.hpp"
    # Valid 4-key Classic MultiplyShiftRX table (V=16, HashShift=28, IndexMask=7)
    # Use pure-python solver on 8 keys to obtain exact solved table_data & seeds!
    keys = [101, 202, 303, 404, 505, 606, 707, 808]
    ref_bundle = _solve_chm01_pure_python(
        keys,
        hash_id=2,
        flags=0,
        max_attempts=128,
        rng_seed=7,
        include_keys=False,
    )
    ref_meta = inspect_wasm_bundle(ref_bundle)
    raw_tbl = ref_bundle[136 : 136 + ref_meta.number_of_table_elements * 2]
    tbl_vals = struct.unpack(f"<{ref_meta.number_of_table_elements}H", raw_tbl)

    hpp.write_text(
        f"""#pragma once
#include <array>
#include <cstdint>
namespace perfecthash::generated::Sample {{
inline constexpr std::uint32_t algorithm_id = 1u;
inline constexpr std::uint32_t hash_function_id = 2u;
inline constexpr std::uint32_t mask_function_id = 2u;
inline constexpr std::uint32_t key_size_bytes = 4u;
inline constexpr std::uint32_t original_key_size_bytes = 4u;
inline constexpr std::uint32_t number_of_keys = 8u;
inline constexpr std::uint32_t number_of_table_elements = 16u;
inline constexpr std::uint32_t hash_mask = 0xFu;
inline constexpr std::uint32_t index_mask = 0x7u;
inline constexpr std::uint64_t downsize_bitmap = 0ULL;
inline constexpr std::uint32_t seed1 = 0x{ref_meta.seeds[0]:08X}u;
inline constexpr std::uint32_t seed2 = 0x{ref_meta.seeds[1]:08X}u;
inline constexpr std::uint32_t seed3 = 0x{ref_meta.seeds[2]:08X}u;
inline constexpr std::uint32_t seed4 = 0u;
inline constexpr std::uint32_t seed5 = 0u;
using table_data_type = std::uint16_t;
inline constexpr std::array<table_data_type, number_of_table_elements> table_data = {{
    {", ".join(hex(v) for v in tbl_vals)}
}};
inline constexpr std::array<std::uint32_t, number_of_keys> keys = {{
    {", ".join(str(k) for k in keys)}
}};
}}
""",
        encoding="utf-8",
    )

    packed = pack_wasm_bundle_from_cpp_header(hpp, include_keys=True)
    meta = inspect_wasm_bundle(packed)
    assert meta.number_of_keys == 8
    assert meta.hash_function_name == "MultiplyShiftRX"
    assert meta.has_embedded_keys is True

    b_file = tmp_path / "from_hpp.phwasm"
    k_file = tmp_path / "keys8.bin"
    b_file.write_bytes(packed)
    k_file.write_bytes(struct.pack("<8I", *keys))
    _verify_bundle_in_wasm(b_file, k_file, 8)


def test_cli_wasm_pack_and_inspect(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    txt_keys = tmp_path / "custom.txt"
    txt_keys.write_text(
        "# Test keys\n" + "\n".join(f"0x{(i + 1) * 17:04x}" for i in range(128)) + "\n",
        encoding="utf-8",
    )
    out_bundle = tmp_path / "custom.phwasm"

    rc_pack = cli_main(
        [
            "wasm",
            "pack",
            str(txt_keys),
            "-o",
            str(out_bundle),
            "--hash-function",
            GoodHashFunction.MultiplyXorShiftMultiplyRX.value,
            "--layout",
            "fastrange",
            "--emit-mjs",
            "--format",
            "json",
        ]
    )
    assert rc_pack == 0
    packed_json = json.loads(capsys.readouterr().out)
    assert packed_json["number_of_keys"] == 128
    assert packed_json["hash_function_name"] == "MultiplyXorShiftMultiplyRX"
    assert (tmp_path / "custom.mjs").is_file()

    rc_inspect = cli_main(["wasm", "inspect", str(out_bundle), "--format", "json"])
    assert rc_inspect == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["number_of_keys"] == 128
    assert inspected["using_fast_range"] is True


@pytest.mark.usefixtures("solver_core")
def test_pack_hologram_compact_pilot_if_wasm_built() -> None:
    if not HOLOGRAM_KEYS.is_file():
        pytest.skip("HologramWorld fixture requires the repository")
    if not CORE_WASM.is_file() or _find_node() is None:
        pytest.skip("WASM core or Node not present")
    bundle = pack_wasm_bundle(
        HOLOGRAM_KEYS,
        algorithm="compact_pilot",
        include_keys=False,
    )
    meta = inspect_wasm_bundle(bundle)
    assert meta.algorithm_name == "CompactPilot"
    assert meta.number_of_keys == 31016
    assert 2.3 < meta.bits_per_key < 3.0


def test_repack_strips_embedded_keys_when_requested(tmp_path: Path) -> None:
    keys = [((i + 1) * 2654435761) & 0xFFFFFFFF for i in range(128)]
    with_keys = _solve_chm01_pure_python(
        keys,
        hash_id=5,
        flags=3,
        max_attempts=64,
        rng_seed=9,
        include_keys=True,
    )
    in_file = tmp_path / "with_keys.phwasm"
    in_file.write_bytes(with_keys)
    meta_in = inspect_wasm_bundle(in_file)
    assert meta_in.has_embedded_keys is True
    assert meta_in.keys_payload_bytes == 128 * 4

    repacked = pack_wasm_bundle(in_file, include_keys=False)
    meta_out = inspect_wasm_bundle(repacked)
    assert meta_out.has_embedded_keys is False
    assert meta_out.keys_payload_bytes == 0
    assert len(repacked) == len(with_keys) - 128 * 4

    out_file = tmp_path / "stripped.phwasm"
    k_file = tmp_path / "keys128.bin"
    out_file.write_bytes(repacked)
    k_file.write_bytes(struct.pack("<128I", *keys))
    _verify_bundle_in_wasm(out_file, k_file, 128)


def test_mshtml_leading_zero_text_and_filename_key_width_inference(
    tmp_path: Path,
) -> None:
    mshtml_txt = REPO_ROOT / "data" / "mshtml-37209.txt"
    if mshtml_txt.is_file():
        vals, width = load_keys_file(mshtml_txt)
        assert width == 4
        assert len(vals) == 37209
        assert vals[0] == 46

    ids_164 = tmp_path / "Ids164.keys"
    ids_164.write_bytes(b"\x01\x00\x00\x00" * 4)
    _, w32 = load_keys_file(ids_164)
    assert w32 == 4

    ids_64 = tmp_path / "Ids-64.keys"
    ids_64.write_bytes(b"\x01\x00\x00\x00\x00\x00\x00\x00" * 2)
    _, w64 = load_keys_file(ids_64)
    assert w64 == 8


def test_64bit_rng_seed_precision_and_cpp_header_comments(tmp_path: Path) -> None:
    txt_keys = tmp_path / "k.txt"
    txt_keys.write_text("\n".join(str(i + 10) for i in range(64)) + "\n")
    b1 = pack_wasm_bundle(txt_keys, rng_seed=(1 << 53))
    b2 = pack_wasm_bundle(txt_keys, rng_seed=(1 << 53) + 1)
    m1 = inspect_wasm_bundle(b1)
    m2 = inspect_wasm_bundle(b2)
    assert m1.seeds != m2.seeds

    # Verify comments and digit separators inside table_data do not corrupt parsing
    keys = [101, 202, 303, 404, 505, 606, 707, 808]
    ref = _solve_chm01_pure_python(
        keys,
        hash_id=2,
        flags=0,
        max_attempts=64,
        rng_seed=7,
        include_keys=False,
    )
    rm = inspect_wasm_bundle(ref)
    vals = struct.unpack(f"<{rm.number_of_table_elements}H", ref[136 : 136 + 32])
    hpp = tmp_path / "Commented_CppHeaderOnly.hpp"
    body_lines = [f"    {vals[i]} /* idx {i} */, // row {i}" for i in range(len(vals))]
    hpp.write_text(
        f"""#pragma once
namespace perfecthash::generated::Commented {{
inline constexpr std::uint32_t algorithm_id = 1u;
inline constexpr std::uint32_t hash_function_id = 2u;
inline constexpr std::uint32_t mask_function_id = 2u;
inline constexpr std::uint32_t key_size_bytes = 4u;
inline constexpr std::uint32_t original_key_size_bytes = 4u;
inline constexpr std::uint32_t number_of_keys = 8u;
inline constexpr std::uint32_t number_of_table_elements = 16u;
inline constexpr std::uint32_t hash_mask = 0xFu;
inline constexpr std::uint32_t index_mask = 0x7u;
inline constexpr std::uint64_t downsize_bitmap = 0ULL;
inline constexpr std::uint32_t seed1 = 0x{rm.seeds[0]:08X}u;
inline constexpr std::uint32_t seed2 = 0x{rm.seeds[1]:08X}u;
inline constexpr std::uint32_t seed3 = 0x{rm.seeds[2]:08X}u;
inline constexpr std::uint32_t seed4 = 0u;
inline constexpr std::uint32_t seed5 = 0u;
using table_data_type = std::uint16_t;
inline constexpr std::array<table_data_type, number_of_table_elements> table_data = {{
{chr(10).join(body_lines)}
}};
inline constexpr std::array<std::uint32_t, number_of_keys> keys = {{
    101, 202, 303, 404, 505, 606, 707, 808
}};
}}
""",
        encoding="utf-8",
    )
    packed = pack_wasm_bundle_from_cpp_header(hpp)
    assert inspect_wasm_bundle(packed).number_of_table_elements == 16

    # Short table_data must raise ValueError rather than silently zero-padding
    bad_hpp = tmp_path / "Short_CppHeaderOnly.hpp"
    bad_hpp.write_text(
        hpp.read_text().replace(body_lines[-1], ""),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="table_data length"):
        pack_wasm_bundle_from_cpp_header(bad_hpp)


def test_default_wasm_max_solve_attempts_by_hash() -> None:
    for hf in (
        GoodHashFunction.MultiplyShiftR,
        GoodHashFunction.MultiplyShiftRX,
        GoodHashFunction.Mulshrolate2RX,
        GoodHashFunction.Mulshrolate4RX,
    ):
        assert default_wasm_max_solve_attempts(hf) == 4096
    for hf in (
        GoodHashFunction.XorShiftMultiplyRX,
        GoodHashFunction.MultiplyXorShiftMultiplyRX,
    ):
        assert default_wasm_max_solve_attempts(hf) == 512


@pytest.mark.parametrize("flag", ["--no-fast-range", "--disable-fast-range"])
@pytest.mark.usefixtures("solver_core")
def test_wasm_cli_layout_defaults_and_opt_out(tmp_path: Path, flag: str) -> None:
    keys = tmp_path / "sample.keys"
    keys.write_bytes(struct.pack("<64I", *range(1, 65)))
    out = tmp_path / "sample.phwasm"
    args = ["wasm", "pack", str(keys), "-o", str(out)]
    assert cli_main(args) == 0
    meta = inspect_wasm_bundle(out.read_bytes())
    assert meta.hash_function_name == "XorShiftMultiplyRX"
    assert meta.using_fast_range
    assert cli_main([*args, flag]) == 0
    classic = inspect_wasm_bundle(out.read_bytes())
    assert not classic.using_fast_range and not classic.using_bipartite
    assert cli_main([*args, flag, "--layout", "fastrange"]) == 2
    assert cli_main([*args, "--algorithm", "compact_pilot", "--fast-range"]) == 2


def test_wasm_core_discovery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(wasm, "_find_node_binary", lambda: "node")
    monkeypatch.delenv("PH_WASM_CORE_PATH", raising=False)
    assert CORE_WASM.read_bytes().startswith(b"\x00asm")
    assert wasm._find_core_wasm_and_node() == (CORE_WASM, "node")
    override = tmp_path / "custom.wasm"
    override.touch()
    monkeypatch.setenv("PH_WASM_CORE_PATH", str(override))
    assert wasm._find_core_wasm_and_node() == (override, "node")
