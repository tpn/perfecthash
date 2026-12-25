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

from perfecthash.cli import main as cli_main
from perfecthash.hash_functions import GoodHashFunction
from perfecthash.wasm import (
    _solve_chm01_pure_python,
    inspect_wasm_bundle,
    pack_wasm_bundle,
    pack_wasm_bundle_from_cpp_header,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HOLOGRAM_KEYS = REPO_ROOT / "keys" / "HologramWorld-31016.keys"
CORE_WASM = REPO_ROOT / "docs" / "guide" / "assets" / "wasm" / "perfecthash-core.wasm"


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


def test_pack_hologram_compact_pilot_if_wasm_built(tmp_path: Path) -> None:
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
