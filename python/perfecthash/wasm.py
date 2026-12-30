# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Pack, inspect, and solve portable PerfectHash WebAssembly (.phwasm1) bundles."""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .hash_functions import GoodHashFunction

PH_WASM_BUNDLE_MAGIC = 0x31574850
PH_WASM_BUNDLE_VERSION = 1
PH_WASM_HEADER_STRUCT = struct.Struct("<20I2Q4I2Q2I")

PH_WASM_FLAG_BIPARTITE = 1 << 0
PH_WASM_FLAG_FASTRANGE = 1 << 1
PH_WASM_FLAG_ASSIGNED16 = 1 << 2
PH_WASM_FLAG_CACHE_SKEW = 1 << 3
PH_WASM_FLAG_EMBEDDED_KEYS = 1 << 4
PH_WASM_FLAG_KEYS_64BIT = 1 << 5
PH_WASM_FLAG_KEYS_DOWNSIZED = 1 << 6

WasmLayoutMode = Literal["fastrange", "fastrange_skew", "classic", "bipartite"]
WasmAlgorithmMode = Literal["chm01", "compact_pilot"]

_HASH_TO_ID: dict[GoodHashFunction, int] = {
    GoodHashFunction.MultiplyShiftR: 1,
    GoodHashFunction.MultiplyShiftRX: 2,
    GoodHashFunction.Mulshrolate2RX: 3,
    GoodHashFunction.Mulshrolate4RX: 4,
    GoodHashFunction.XorShiftMultiplyRX: 5,
    GoodHashFunction.MultiplyXorShiftMultiplyRX: 6,
}

_ID_TO_HASH_NAME: dict[int, str] = {v: k.value for k, v in _HASH_TO_ID.items()}

_LAYOUT_FLAGS: dict[WasmLayoutMode, int] = {
    "classic": 0,
    "bipartite": PH_WASM_FLAG_BIPARTITE,
    "fastrange": PH_WASM_FLAG_BIPARTITE | PH_WASM_FLAG_FASTRANGE,
    "fastrange_skew": (
        PH_WASM_FLAG_BIPARTITE | PH_WASM_FLAG_FASTRANGE | PH_WASM_FLAG_CACHE_SKEW
    ),
}


class WasmBundleMetadata(BaseModel):
    """Metadata decoded from a .phwasm1 bundle header.

    ``table_bytes`` and ``bits_per_key`` measure the index without payload
    padding or embedded keys. ``total_bundle_bytes`` is the input length. The
    ``bank``, ``mask`` and ``seeds`` fields apply to Chm01. The shard fields,
    from ``global_seed`` to ``remap_count``, apply to CompactPilot.
    """

    model_config = ConfigDict(frozen=True)

    version: int
    algorithm_id: int
    algorithm_name: str
    hash_function_id: int
    hash_function_name: str
    flags: int
    using_bipartite: bool
    using_fast_range: bool
    using_assigned16: bool
    using_cache_skew: bool
    has_embedded_keys: bool
    keys_64bit: bool
    keys_downsized: bool
    key_size_bytes: int
    original_key_size_bytes: int
    assigned_element_size_bytes: int
    number_of_keys: int
    number_of_table_elements: int
    bank1_elements: int
    bank2_elements: int
    hash_mask: int
    index_mask: int
    seeds: tuple[int, int, int, int, int]
    solve_attempts: int
    downsize_bitmap: int
    global_seed: int
    num_parts: int
    buckets_per_part: int
    slots_per_part: int
    remap_count: int
    table_bytes: int
    bits_per_key: float
    table_payload_bytes: int
    keys_payload_bytes: int
    total_bundle_bytes: int


def _align_up(value: int, alignment: int) -> int:
    mask = alignment - 1
    return (value + mask) & ~mask


def inspect_wasm_bundle(
    source: Path | bytes | bytearray | memoryview,
) -> WasmBundleMetadata:
    """Validate and decode a .phwasm1 bundle header.

    This checks the header and payload sizes without running any lookups. Pass
    a :class:`~pathlib.Path` to read a file. String paths are not accepted.

    Raises:
        ValueError: The bundle is truncated, inconsistent or unsupported.
    """
    raw = source.read_bytes() if isinstance(source, Path) else bytes(source)
    if len(raw) < PH_WASM_HEADER_STRUCT.size:
        msg = (
            f"Buffer too small ({len(raw)} bytes) for a "
            f"{PH_WASM_HEADER_STRUCT.size}-byte .phwasm1 header."
        )
        raise ValueError(msg)

    fields = PH_WASM_HEADER_STRUCT.unpack_from(raw, 0)
    (
        magic,
        version,
        algorithm_id,
        hash_id,
        flags,
        key_size_bytes,
        orig_key_size_bytes,
        assigned_elem_bytes,
        number_of_keys,
        number_of_elements,
        bank1,
        bank2,
        hash_mask,
        index_mask,
        seed1,
        seed2,
        seed3,
        seed4,
        seed5,
        solve_attempts,
        downsize_bitmap,
        global_seed,
        num_parts,
        buckets_per_part,
        slots_per_part,
        remap_count,
        _total_buckets,
        _total_slots,
        table_payload_bytes,
        keys_payload_bytes,
    ) = fields

    if magic != PH_WASM_BUNDLE_MAGIC:
        raise ValueError(f"Invalid .phwasm1 magic: 0x{magic:08x}")
    if version != PH_WASM_BUNDLE_VERSION:
        raise ValueError(f"Unsupported .phwasm1 version: {version}")
    if number_of_keys <= 0:
        raise ValueError("Bundle reports zero keys.")
    if orig_key_size_bytes not in (4, 8):
        raise ValueError(f"Unsupported original_key_size_bytes: {orig_key_size_bytes}")

    # Enforce the core solver limits even when the bundle omits its keys.
    # A CHM forest has fewer edges than vertices across both banks.
    if (
        number_of_keys > 1 << 26
        or (algorithm_id == 1 and number_of_keys >= number_of_elements)
        or (algorithm_id == 2 and number_of_keys > 64 * number_of_elements)
    ):
        raise ValueError("Infeasible key count for the WASM table geometry")

    expected_keys_bytes = number_of_keys * orig_key_size_bytes
    if len(raw) + table_payload_bytes + expected_keys_bytes >= 0x7FFFFFFF:
        raise ValueError("Bundle payload exceeds the WASM memory limit.")
    expected_total = (
        PH_WASM_HEADER_STRUCT.size + table_payload_bytes + keys_payload_bytes
    )
    if len(raw) < expected_total:
        msg = (
            f"Truncated .phwasm1 bundle: expected >= {expected_total} bytes, "
            f"got {len(raw)}."
        )
        raise ValueError(msg)

    has_embedded_flag = bool(flags & PH_WASM_FLAG_EMBEDDED_KEYS)
    if keys_payload_bytes > 0:
        if not has_embedded_flag or keys_payload_bytes != expected_keys_bytes:
            msg = (
                f"Inconsistent embedded keys payload: flags=0x{flags:x}, "
                f"keys_payload_bytes={keys_payload_bytes} "
                f"(expected {expected_keys_bytes})."
            )
            raise ValueError(msg)
    elif has_embedded_flag:
        raise ValueError(
            "Bundle sets PH_WASM_FLAG_EMBEDDED_KEYS with zero keys_payload_bytes."
        )

    if algorithm_id == 1:
        if hash_id not in _ID_TO_HASH_NAME:
            raise ValueError(f"Unsupported Chm01 hash_function_id: {hash_id}")
        if key_size_bytes != 4:
            raise ValueError(f"Invalid Chm01 key_size_bytes: {key_size_bytes}")
        if assigned_elem_bytes not in (2, 4):
            raise ValueError(
                f"Invalid assigned_element_size_bytes: {assigned_elem_bytes}"
            )
        if bool(flags & PH_WASM_FLAG_ASSIGNED16) != (assigned_elem_bytes == 2):
            raise ValueError(
                "PH_WASM_FLAG_ASSIGNED16 disagrees with assigned_element_size_bytes."
            )
        if assigned_elem_bytes == 2 and number_of_keys > 65536:
            raise ValueError("Assigned16 bundle exceeds 65536 keys.")
        if orig_key_size_bytes == 4 and downsize_bitmap != 0:
            raise ValueError("32-bit key bundle cannot set downsize_bitmap.")
        if downsize_bitmap != 0 and downsize_bitmap.bit_count() > 32:
            raise ValueError("downsize_bitmap selects more than 32 bit positions.")
        table_bytes = number_of_elements * assigned_elem_bytes
        if number_of_elements <= 0 or table_bytes > table_payload_bytes:
            raise ValueError("Invalid Chm01 table payload dimensions.")
        if flags & PH_WASM_FLAG_FASTRANGE:
            expected_imask = 0xFFFF if assigned_elem_bytes == 2 else 0xFFFFFFFF
            if (
                not (flags & PH_WASM_FLAG_BIPARTITE)
                or bank1 <= 0
                or bank2 <= 0
                or bank1 + bank2 != number_of_elements
                or index_mask != expected_imask
            ):
                raise ValueError("Invalid FastRange Chm01 bank/mask geometry.")
        else:
            bank_cap = hash_mask + 1
            idx_cap = index_mask + 1
            if (
                hash_mask <= 0
                or (bank_cap & (bank_cap - 1)) != 0
                or index_mask <= 0
                or (idx_cap & (idx_cap - 1)) != 0
                or idx_cap < number_of_keys
                or idx_cap > number_of_elements
                or (assigned_elem_bytes == 2 and idx_cap > 65536)
            ):
                raise ValueError("Invalid power-of-two Chm01 mask geometry.")
            if flags & PH_WASM_FLAG_BIPARTITE:
                if (
                    bank1 != bank_cap
                    or bank2 != bank_cap
                    or bank_cap * 2 != number_of_elements
                ):
                    raise ValueError(
                        "Invalid bipartite power-of-two Chm01 bank geometry."
                    )
            elif bank1 != bank_cap or bank2 != 0 or bank_cap != number_of_elements:
                raise ValueError("Invalid classic power-of-two Chm01 bank geometry.")
            if hash_id != 1:
                shift_b1 = seed3 & 0x1F
                if shift_b1 == 0 or (1 << (32 - shift_b1)) > bank_cap:
                    raise ValueError("Unsafe RX Seed3 shift for Chm01 bank capacity.")
        alg_name = "Chm01"
        hash_name = _ID_TO_HASH_NAME[hash_id]
    elif algorithm_id == 2:
        if (
            num_parts <= 0
            or buckets_per_part <= 0
            or slots_per_part <= 0
            or key_size_bytes != orig_key_size_bytes
            or downsize_bitmap != 0
            or num_parts * buckets_per_part != number_of_elements
            or num_parts * slots_per_part < number_of_keys
            or num_parts * slots_per_part - number_of_keys != remap_count
        ):
            raise ValueError("Invalid CompactPilot bundle geometry.")
        pilots_padded = _align_up(number_of_elements, 4)
        if pilots_padded + remap_count * 4 > table_payload_bytes:
            raise ValueError("Truncated CompactPilot table payload.")
        alg_name = "CompactPilot"
        hash_name = "CompactPilot"
        table_bytes = number_of_elements + remap_count * 4
    else:
        raise ValueError(f"Unsupported .phwasm1 algorithm ID: {algorithm_id}")

    bits_per_key = round((table_bytes * 8.0) / number_of_keys, 2)

    return WasmBundleMetadata(
        version=version,
        algorithm_id=algorithm_id,
        algorithm_name=alg_name,
        hash_function_id=hash_id,
        hash_function_name=hash_name,
        flags=flags,
        using_bipartite=bool(flags & PH_WASM_FLAG_BIPARTITE),
        using_fast_range=bool(flags & PH_WASM_FLAG_FASTRANGE),
        using_assigned16=bool(flags & PH_WASM_FLAG_ASSIGNED16),
        using_cache_skew=bool(flags & PH_WASM_FLAG_CACHE_SKEW),
        has_embedded_keys=bool(flags & PH_WASM_FLAG_EMBEDDED_KEYS),
        keys_64bit=bool(flags & PH_WASM_FLAG_KEYS_64BIT),
        keys_downsized=bool(flags & PH_WASM_FLAG_KEYS_DOWNSIZED),
        key_size_bytes=key_size_bytes,
        original_key_size_bytes=orig_key_size_bytes,
        assigned_element_size_bytes=assigned_elem_bytes,
        number_of_keys=number_of_keys,
        number_of_table_elements=number_of_elements,
        bank1_elements=bank1,
        bank2_elements=bank2,
        hash_mask=hash_mask,
        index_mask=index_mask,
        seeds=(seed1, seed2, seed3, seed4, seed5),
        solve_attempts=solve_attempts,
        downsize_bitmap=downsize_bitmap,
        global_seed=global_seed,
        num_parts=num_parts,
        buckets_per_part=buckets_per_part,
        slots_per_part=slots_per_part,
        remap_count=remap_count,
        table_bytes=table_bytes,
        bits_per_key=bits_per_key,
        table_payload_bytes=table_payload_bytes,
        keys_payload_bytes=keys_payload_bytes,
        total_bundle_bytes=len(raw),
    )


def format_wasm_bundle_markdown(meta: WasmBundleMetadata) -> str:
    """Return a Markdown summary of bundle metadata."""
    layout = (
        "CompactPilot"
        if meta.algorithm_id == 2
        else (
            "FastRange+CacheSkew"
            if meta.using_cache_skew
            else (
                "FastRange"
                if meta.using_fast_range
                else ("BipartitePow2" if meta.using_bipartite else "ClassicPow2")
            )
        )
    )
    lines = [
        f"# PerfectHash WASM Bundle ({meta.algorithm_name})",
        "",
        f"- **Keys**: {meta.number_of_keys:,} ({meta.original_key_size_bytes * 8}-bit)",
        f"- **Layout**: `{layout}` · **Hash**: `{meta.hash_function_name}`",
        (
            f"- **Table Footprint**: {meta.table_bytes:,} B "
            f"({meta.table_bytes / 1024:.2f} KiB · "
            f"**{meta.bits_per_key:.2f} bits/key**)"
        ),
        (
            f"- **Bundle Size**: {meta.total_bundle_bytes:,} B "
            f"(embedded keys: `{'yes' if meta.has_embedded_keys else 'no'}`)"
        ),
    ]
    if meta.algorithm_id == 1:
        seed_hex = ", ".join(f"0x{s:08X}" for s in meta.seeds)
        lines.append(f"- **Seeds**: `[{seed_hex}]`")
        if meta.downsize_bitmap:
            lines.append(f"- **DownsizeBitmap**: `0x{meta.downsize_bitmap:016X}`")
    else:
        lines.append(
            f"- **Shards**: {meta.num_parts} x {meta.buckets_per_part:,} buckets "
            f"(remap: {meta.remap_count:,} slots)"
        )
    return "\n".join(lines)


def _serialize_chm01_bundle(
    *,
    hash_function_id: int,
    flags: int,
    key_size_bytes: int,
    original_key_size_bytes: int,
    assigned_elem_bytes: int,
    number_of_keys: int,
    number_of_elements: int,
    bank1_elements: int,
    bank2_elements: int,
    hash_mask: int,
    index_mask: int,
    seeds: tuple[int, int, int, int, int],
    solve_attempts: int,
    downsize_bitmap: int,
    table_values: list[int],
    keys_values: list[int] | None,
) -> bytes:
    elem_fmt = "<H" if assigned_elem_bytes == 2 else "<I"
    raw_table = bytearray(number_of_elements * assigned_elem_bytes)
    for idx, val in enumerate(table_values):
        struct.pack_into(elem_fmt, raw_table, idx * assigned_elem_bytes, val)

    table_payload_len = _align_up(len(raw_table), 8)
    raw_table.extend(b"\x00" * (table_payload_len - len(raw_table)))

    effective_flags = flags
    raw_keys = bytearray()
    if keys_values is not None:
        effective_flags |= PH_WASM_FLAG_EMBEDDED_KEYS
        key_fmt = "<Q" if original_key_size_bytes == 8 else "<I"
        raw_keys = bytearray(number_of_keys * original_key_size_bytes)
        for idx, kval in enumerate(keys_values):
            struct.pack_into(key_fmt, raw_keys, idx * original_key_size_bytes, kval)

    header = PH_WASM_HEADER_STRUCT.pack(
        PH_WASM_BUNDLE_MAGIC,
        PH_WASM_BUNDLE_VERSION,
        1,  # PhWasmAlgorithmChm01
        hash_function_id,
        effective_flags,
        key_size_bytes,
        original_key_size_bytes,
        assigned_elem_bytes,
        number_of_keys,
        number_of_elements,
        bank1_elements,
        bank2_elements,
        hash_mask,
        index_mask,
        seeds[0],
        seeds[1],
        seeds[2],
        seeds[3],
        seeds[4],
        solve_attempts,
        downsize_bitmap,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        len(raw_table),
        len(raw_keys),
    )
    return header + bytes(raw_table) + bytes(raw_keys)


_CONST_RE = re.compile(
    r"(?:inline|static)\s+constexpr\s+std::uint(?:32|64)_t\s+([a-z0-9_]+)\s*=\s*"
    r"(0x[0-9A-Fa-f]+|[0-9]+)(?:ULL|u)?\s*;"
)
_ARRAY_RE = re.compile(
    r"inline\s+constexpr\s+std::array<([^,>]+),\s*[a-z0-9_]+>\s+"
    r"(table_data|keys)\s*=\s*\{([^}]*)\}\s*;",
    re.DOTALL,
)
_INT_LITERAL_RE = re.compile(r"0x[0-9A-Fa-f]+|[0-9]+")


def pack_wasm_bundle_from_cpp_header(
    header_path: Path,
    *,
    include_keys: bool = True,
) -> bytes:
    """Convert a generated ``*_CppHeaderOnly.hpp`` file to a .phwasm1 bundle.

    The conversion copies the solved seeds and vertex array. If the header has
    keys and the WASM core and Node.js are available, it also checks that every
    key maps to a distinct slot.

    Args:
        header_path: Chm01 header written by ``PerfectHashCreate``.
        include_keys: Embed the header's keys when it contains them.

    Raises:
        ValueError: The header is incomplete, unsupported or fails verification.
    """
    text = header_path.read_text(encoding="utf-8")
    consts: dict[str, int] = {
        m.group(1): int(m.group(2), 0) for m in _CONST_RE.finditer(text)
    }
    required = (
        "algorithm_id",
        "hash_function_id",
        "key_size_bytes",
        "original_key_size_bytes",
        "number_of_keys",
        "number_of_table_elements",
        "hash_mask",
        "index_mask",
        "downsize_bitmap",
        "seed1",
        "seed2",
        "seed3",
        "seed4",
        "seed5",
    )
    missing = [k for k in required if k not in consts]
    if missing:
        msg = f"Header {header_path} is missing expected constants: {missing}"
        raise ValueError(msg)

    if consts["algorithm_id"] != 1:
        alg_val = consts["algorithm_id"]
        msg = (
            f"Header {header_path} uses unsupported algorithm_id={alg_val} "
            "(expected 1 / Chm01)."
        )
        raise ValueError(msg)
    if consts.get("mask_function_id", 2) != 2:
        mask_val = consts.get("mask_function_id")
        msg = (
            f"Header {header_path} uses unsupported mask_function_id={mask_val} "
            "(expected And)."
        )
        raise ValueError(msg)
    if consts["hash_function_id"] not in _ID_TO_HASH_NAME:
        hash_val = consts["hash_function_id"]
        raise ValueError(
            f"Header {header_path} uses unsupported hash_function_id={hash_val}."
        )
    if "inline constexpr bool kSupported = false;" in text:
        raise ValueError(
            f"Header {header_path} marks kSupported = false for standalone lookup."
        )

    arrays: dict[str, list[int]] = {}
    for match in _ARRAY_RE.finditer(text):
        arr_name = match.group(2)
        body_no_block = re.sub(r"/\*.*?\*/", " ", match.group(3), flags=re.DOTALL)
        body_clean = re.sub(r"//[^\n]*", " ", body_no_block).replace("'", "")
        arrays[arr_name] = [int(tok, 0) for tok in _INT_LITERAL_RE.findall(body_clean)]

    if "table_data" not in arrays:
        raise ValueError(f"Header {header_path} does not contain table_data array.")
    if len(arrays["table_data"]) != consts["number_of_table_elements"]:
        got_elems = len(arrays["table_data"])
        exp_elems = consts["number_of_table_elements"]
        msg = (
            f"Header {header_path} table_data length ({got_elems}) "
            f"does not match number_of_table_elements ({exp_elems})."
        )
        raise ValueError(msg)
    if "keys" in arrays and len(arrays["keys"]) != consts["number_of_keys"]:
        msg = (
            f"Header {header_path} keys length ({len(arrays['keys'])}) "
            f"does not match number_of_keys ({consts['number_of_keys']})."
        )
        raise ValueError(msg)

    assigned16 = "using table_data_type = std::uint16_t;" in text
    elem_cap = 0xFFFF if assigned16 else 0xFFFFFFFF
    if any(v < 0 or v > elem_cap for v in arrays["table_data"]):
        raise ValueError(
            f"Header {header_path} contains table_data element outside {elem_cap:#x}."
        )
    using_fastrange = "bank1_elements" in consts and "bank2_elements" in consts
    using_bipartite = using_fastrange or ("constexpr std::size_t bank2_base" in text)

    orig_key_bytes = 8 if consts["original_key_size_bytes"] > 4 else 4
    key_bytes = 4 if consts["key_size_bytes"] <= 4 else 8
    flags = 0
    if using_bipartite:
        flags |= PH_WASM_FLAG_BIPARTITE
    if using_fastrange:
        flags |= PH_WASM_FLAG_FASTRANGE
    if assigned16:
        flags |= PH_WASM_FLAG_ASSIGNED16
    if orig_key_bytes == 8:
        flags |= PH_WASM_FLAG_KEYS_64BIT
    if consts["downsize_bitmap"] != 0:
        flags |= PH_WASM_FLAG_KEYS_DOWNSIZED

    bank1 = consts.get(
        "bank1_elements",
        (
            (consts["hash_mask"] + 1)
            if using_bipartite
            else consts["number_of_table_elements"]
        ),
    )
    bank2 = consts.get("bank2_elements", bank1 if using_bipartite else 0)

    all_keys = arrays.get("keys")
    keys_list = all_keys if include_keys else None
    bundle = _serialize_chm01_bundle(
        hash_function_id=consts["hash_function_id"],
        flags=flags,
        key_size_bytes=key_bytes,
        original_key_size_bytes=orig_key_bytes,
        assigned_elem_bytes=2 if assigned16 else 4,
        number_of_keys=consts["number_of_keys"],
        number_of_elements=consts["number_of_table_elements"],
        bank1_elements=bank1,
        bank2_elements=bank2,
        hash_mask=consts["hash_mask"],
        index_mask=consts["index_mask"],
        seeds=(
            consts["seed1"],
            consts["seed2"],
            consts["seed3"],
            consts["seed4"],
            consts["seed5"],
        ),
        solve_attempts=1,
        downsize_bitmap=consts["downsize_bitmap"],
        table_values=arrays["table_data"],
        keys_values=keys_list,
    )
    inspect_wasm_bundle(bundle)
    if all_keys is not None:
        _verify_serialized_bundle_if_runtime_available(
            bundle,
            all_keys,
            orig_key_bytes,
        )
    return bundle


def load_keys_file(
    keys_path: Path,
    *,
    key_size_bytes: Literal[4, 8] | None = None,
) -> tuple[list[int], Literal[4, 8]]:
    """Read a binary, .txt or .csv key file and return its keys and byte width.

    Text accepts decimal and prefixed integers separated by whitespace or
    commas, with ``#`` and ``//`` comments. An explicit width overrides
    detection from the text values or a binary name ending in ``64.keys``.

    Raises:
        ValueError: The file is empty, malformed or exceeds the chosen width.
    """
    raw = keys_path.read_bytes()
    suffix = keys_path.suffix.lower()

    if suffix in {".txt", ".csv"}:
        text = raw.decode("utf-8")
        values: list[int] = []
        max_val = 0
        for line_no, raw_line in enumerate(text.splitlines(), 1):
            cleaned = re.sub(r"(#|//).*$", "", raw_line).strip()
            if not cleaned:
                continue
            for tok in re.split(r"[\s,]+", cleaned):
                if not tok:
                    continue
                if "_" in tok:
                    raise ValueError(
                        f"Invalid integer token {tok!r} on line {line_no}."
                    )
                val = int(tok, 0) if re.match(r"^[+-]?0[xXbBoO]", tok) else int(tok, 10)
                if val < 0 or val > 0xFFFFFFFFFFFFFFFF:
                    msg = f"Key {tok!r} on line {line_no} outside uint64 range."
                    raise ValueError(msg)
                if val > max_val:
                    max_val = val
                values.append(val)
        if not values:
            raise ValueError(f"No keys found in {keys_path}")
        width: Literal[4, 8] = (
            key_size_bytes
            if key_size_bytes is not None
            else (8 if max_val > 0xFFFFFFFF else 4)
        )
        if width == 4 and max_val > 0xFFFFFFFF:
            raise ValueError(f"{keys_path} contains 64-bit keys (> 2^32 - 1).")
        return values, width

    width = (
        key_size_bytes
        if key_size_bytes is not None
        else (
            8 if re.search(r"(?:^|\D)64\.keys$", keys_path.name, re.IGNORECASE) else 4
        )
    )
    if len(raw) == 0 or len(raw) % width != 0:
        msg = f"Binary key file {keys_path} ({len(raw)} B) not divisible by {width}."
        raise ValueError(msg)
    count = len(raw) // width
    fmt = f"<{count}{'Q' if width == 8 else 'I'}"
    return list(struct.unpack(fmt, raw)), width


def _rotr32(val: int, shift: int) -> int:
    s = shift & 31
    if s == 0:
        return val & 0xFFFFFFFF
    v = val & 0xFFFFFFFF
    return ((v >> s) | ((v << (32 - s)) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _splitmix64(val: int) -> int:
    x = val & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    return x


def _find_node_binary() -> str | None:
    env_node = os.environ.get("PH_WASM_NODE")
    if env_node and Path(env_node).is_file():
        return env_node
    found = shutil.which("node")
    if found:
        return found
    user_conda_node = Path.home() / "miniforge3" / "bin" / "node"
    if user_conda_node.is_file():
        return str(user_conda_node)
    return None


def _find_core_wasm_and_node() -> tuple[Path, str] | None:
    env_wasm = os.environ.get("PH_WASM_CORE_PATH")
    if env_wasm and Path(env_wasm).is_file():
        core_wasm = Path(env_wasm)
    else:
        core_wasm = Path(__file__).resolve().parent / "_wasm" / "perfecthash-core.wasm"
    if not core_wasm.is_file():
        repo_root = Path(__file__).resolve().parents[2]
        core_wasm = (
            repo_root / "docs" / "guide" / "assets" / "wasm" / "perfecthash-core.wasm"
        )
    if not core_wasm.is_file():
        return None
    node = _find_node_binary()
    if not node:
        return None
    return core_wasm, node


_NODE_VERIFY_BUNDLE_SCRIPT = r"""
import fs from "node:fs";
const [corePath, bundlePath, keysBinPath, nStr] = process.argv.slice(2);
const count = Number(nStr);
const inst = new WebAssembly.Instance(
  new WebAssembly.Module(fs.readFileSync(corePath))
);
const E = inst.exports, mem = E.memory;
const bundle = fs.readFileSync(bundlePath);
const keys = fs.readFileSync(keysBinPath);
const bPtr = E.PhWasmAlloc(bundle.length, 16);
new Uint8Array(mem.buffer, bPtr, bundle.length).set(bundle);
const kPtr = E.PhWasmAlloc(keys.length, 16);
new Uint8Array(mem.buffer, kPtr, keys.length).set(keys);
const outPtr = E.PhWasmAlloc(8, 8);
const st = E.PhWasmLoadBundle(bPtr, bundle.length, outPtr, 0);
if (st !== 0) {
  console.error(`PhWasmLoadBundle returned status ${st}`);
  process.exit(10 + st);
}
const descPtr = new DataView(mem.buffer).getUint32(outPtr, true);
const ver = E.PhWasmVerifyTable(descPtr, kPtr, count);
if (ver !== 0) {
  console.error(`PhWasmVerifyTable returned status ${ver}`);
  process.exit(30 + ver);
}
"""


def _verify_serialized_bundle_if_runtime_available(
    bundle: bytes,
    keys: list[int],
    key_width_bytes: int,
) -> None:
    runtime = _find_core_wasm_and_node()
    if runtime is None:
        return
    core_wasm, node_bin = runtime
    with tempfile.TemporaryDirectory(prefix="ph-wasm-verify-") as tmp:
        work = Path(tmp)
        b_path = work / "bundle.phwasm"
        k_path = work / "keys.bin"
        s_path = work / "verify.mjs"
        b_path.write_bytes(bundle)
        fmt = f"<{len(keys)}{'Q' if key_width_bytes == 8 else 'I'}"
        k_path.write_bytes(struct.pack(fmt, *keys))
        s_path.write_text(_NODE_VERIFY_BUNDLE_SCRIPT, encoding="utf-8")
        res = subprocess.run(
            [
                node_bin,
                str(s_path),
                str(core_wasm),
                str(b_path),
                str(k_path),
                str(len(keys)),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            detail = res.stderr.strip() or f"exit code {res.returncode}"
            raise ValueError(f"Header-packed WASM bundle failed verification: {detail}")


def _strip_embedded_keys_from_bundle(raw: bytes) -> bytes:
    meta = inspect_wasm_bundle(raw)
    if meta.keys_payload_bytes == 0 and not meta.has_embedded_keys:
        return raw[: PH_WASM_HEADER_STRUCT.size + meta.table_payload_bytes]
    fields = list(PH_WASM_HEADER_STRUCT.unpack_from(raw, 0))
    fields[4] &= ~PH_WASM_FLAG_EMBEDDED_KEYS
    fields[29] = 0
    new_header = PH_WASM_HEADER_STRUCT.pack(*fields)
    table_slice = raw[
        PH_WASM_HEADER_STRUCT.size : PH_WASM_HEADER_STRUCT.size
        + meta.table_payload_bytes
    ]
    stripped = new_header + table_slice
    inspect_wasm_bundle(stripped)
    return stripped


_NODE_PACK_SCRIPT = r"""
import fs from "node:fs";
const [corePath, keysBinPath, cfgJson, outPath] = process.argv.slice(2);
const cfg = JSON.parse(cfgJson);
const coreBytes = fs.readFileSync(corePath);
const inst = new WebAssembly.Instance(new WebAssembly.Module(coreBytes));
const E = inst.exports, mem = E.memory;
const keysBuf = fs.readFileSync(keysBinPath);
const kPtr = E.PhWasmAlloc(keysBuf.length, 16);
new Uint8Array(mem.buffer, kPtr, keysBuf.length).set(keysBuf);
const outPtr = E.PhWasmAlloc(8, 8);
let st;
if (cfg.algorithm === "compact_pilot") {
  st = E.PhWasmSolveCompactPilot(
    kPtr, cfg.count, cfg.width, cfg.maxAttempts, BigInt(cfg.seed), outPtr
  );
} else {
  st = E.PhWasmSolveChm01(
    kPtr, cfg.count, cfg.width, cfg.hashId,
    cfg.flags, cfg.maxAttempts, BigInt(cfg.seed), outPtr
  );
}
if (st !== 0) {
  console.error(`WASM solver returned status ${st}`);
  process.exit(st + 10);
}
const descPtr = new DataView(mem.buffer).getUint32(outPtr, true);
if (E.PhWasmVerifyTable(descPtr, kPtr, cfg.count) !== 0) {
  console.error("WASM verification failed");
  process.exit(20);
}
const inc = cfg.includeKeys ? 1 : 0;
const bSize = E.PhWasmExportBundleSize(descPtr, inc);
const bPtr = E.PhWasmAlloc(bSize, 16);
const wPtr = E.PhWasmAlloc(4, 8);
const kArg = inc ? kPtr : 0;
if (E.PhWasmExportBundle(descPtr, kArg, inc, bPtr, bSize, wPtr) !== 0) {
  console.error("WASM export failed");
  process.exit(21);
}
fs.writeFileSync(outPath, new Uint8Array(mem.buffer, bPtr, bSize));
"""


def _solve_chm01_pure_python(
    keys32: list[int],
    *,
    hash_id: int,
    flags: int,
    max_attempts: int,
    rng_seed: int,
    include_keys: bool,
) -> bytes:
    """Pure-Python XOR-degree peeling fallback when Node/WASM runtime isn't present."""
    n = len(keys32)
    if len(set(keys32)) != n:
        raise ValueError("Input contains duplicate keys.")
    using_skew = bool(flags & PH_WASM_FLAG_CACHE_SKEW)
    using_fr = bool(flags & PH_WASM_FLAG_FASTRANGE) or using_skew
    using_bi = bool(flags & PH_WASM_FLAG_BIPARTITE) or using_fr
    if not using_bi and 0 in keys32:
        raise ValueError("Classic non-bipartite Chm01 does not support literal key 0.")

    eff_flags = flags
    if using_fr:
        eff_flags |= PH_WASM_FLAG_FASTRANGE | PH_WASM_FLAG_BIPARTITE
        assigned16 = n <= 65536
        half = _align_up(n + ((n + 19) // 20) + 8, 32 if assigned16 else 16)
        half = max(half, 16)
        bank1 = half
        bank2 = half
        if using_skew:
            page = 2048 if assigned16 else 1024
            target = 1056 if assigned16 else 528
            if bank1 > 8 * page:
                bank1 += (target - bank1) & (page - 1)
        num_vertices = bank1 + bank2
        hash_shift = 0
        hash_mask = 0
        index_mask = 0xFFFF if assigned16 else 0xFFFFFFFF
    else:
        if using_bi:
            eff_flags |= PH_WASM_FLAG_BIPARTITE
        edges = 8
        while edges < n:
            edges <<= 1
        num_vertices = edges << 1
        assigned16 = (num_vertices - 1) <= 0xFFFF and edges <= 0x8000 and n <= 0x7FFF
        if using_bi:
            bank1 = num_vertices >> 1
            bank2 = bank1
            hash_shift = 32 - (bank1 & -bank1).bit_length() + 1
            hash_mask = bank1 - 1
        else:
            bank1 = num_vertices
            bank2 = 0
            hash_shift = 32 - (num_vertices & -num_vertices).bit_length() + 1
            hash_mask = num_vertices - 1
        index_mask = edges - 1

    if assigned16:
        eff_flags |= PH_WASM_FLAG_ASSIGNED16

    rng_state = rng_seed if rng_seed != 0 else 0x123456789ABCDEF0
    for attempt in range(max_attempts):
        rng_state = (rng_state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        da = _splitmix64(rng_state)
        rng_state = (rng_state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        db = _splitmix64(rng_state)
        rng_state = (rng_state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        dc = _splitmix64(rng_state)

        s1 = (da & 0xFFFFFFFF) | 1
        s2 = ((da >> 32) & 0xFFFFFFFF) | 1
        s4 = ((db & 0xFFFFFFFF) | 1) if hash_id in (4, 6) else 0
        s5 = (((db >> 32) & 0xFFFFFFFF) | 1) if hash_id in (4, 6) else 0
        if not using_bi and hash_id == 2 and (attempt & 1) == 0:
            s2 = (s2 & ~3) | 2

        if using_fr:
            b1 = 1 + ((dc & 0xFF) % 31)
            b2 = 1 + (((dc >> 8) & 0xFF) % 31)
            b3 = 1 + (((dc >> 16) & 0xFF) % 31)
        elif hash_id == 1:
            b1 = (dc & 0xFF) % (hash_shift + 1)
            b2 = ((dc >> 8) & 0xFF) % (hash_shift + 1)
            if not using_bi and b2 == b1:
                b2 = (b2 + 1) % (hash_shift + 1)
            b3 = 0
        else:
            b1 = hash_shift
            b2 = 1 + (((dc >> 8) & 0xFF) % 31)
            b3 = 1 + (((dc >> 16) & 0xFF) % 31)
            if not using_bi and b3 == b2:
                b3 = (b3 % 31) + 1
        s3 = (b1 & 0x1F) | ((b2 & 0x1F) << 8) | ((b3 & 0x1F) << 16)

        degree = [0] * num_vertices
        xor_edge = [0] * num_vertices
        edge_xor = [0] * n
        self_loop = False
        b2_base = (hash_mask + 1) if (using_bi and not using_fr) else 0

        for idx, k in enumerate(keys32):
            if using_fr:
                if hash_id == 1:
                    u1 = _rotr32((k * s1) & 0xFFFFFFFF, b1)
                    u2 = _rotr32((k * s2) & 0xFFFFFFFF, b2)
                elif hash_id == 2:
                    u1 = (k * s1) & 0xFFFFFFFF
                    u2 = (k * s2) & 0xFFFFFFFF
                elif hash_id == 3:
                    u1 = _rotr32((k * s1) & 0xFFFFFFFF, b2)
                    u2 = _rotr32((k * s2) & 0xFFFFFFFF, b3)
                elif hash_id == 5:
                    u1 = ((k ^ (k >> b2)) * s1) & 0xFFFFFFFF
                    u2 = ((k ^ (k >> b3)) * s2) & 0xFFFFFFFF
                elif hash_id == 6:
                    p1 = (k * s1) & 0xFFFFFFFF
                    p2 = (k * s2) & 0xFFFFFFFF
                    u1 = ((p1 ^ (p1 >> b2)) * s4) & 0xFFFFFFFF
                    u2 = ((p2 ^ (p2 >> b3)) * s5) & 0xFFFFFFFF
                else:
                    u1 = (_rotr32((k * s1) & 0xFFFFFFFF, b2) * s4) & 0xFFFFFFFF
                    u2 = (_rotr32((k * s2) & 0xFFFFFFFF, b3) * s5) & 0xFFFFFFFF
                v1 = (u1 * bank1) >> 32
                v2 = bank1 + ((u2 * bank2) >> 32)
            else:
                if hash_id == 1:
                    v1 = (((k * s1) & 0xFFFFFFFF) >> b1) & hash_mask
                    v2 = b2_base + ((((k * s2) & 0xFFFFFFFF) >> b2) & hash_mask)
                elif hash_id == 2:
                    v1 = ((k * s1) & 0xFFFFFFFF) >> b1
                    v2 = b2_base + (((k * s2) & 0xFFFFFFFF) >> b1)
                elif hash_id == 3:
                    v1 = _rotr32((k * s1) & 0xFFFFFFFF, b2) >> b1
                    v2 = b2_base + (_rotr32((k * s2) & 0xFFFFFFFF, b3) >> b1)
                elif hash_id == 5:
                    v1 = (((k ^ (k >> b2)) * s1) & 0xFFFFFFFF) >> b1
                    v2 = b2_base + ((((k ^ (k >> b3)) * s2) & 0xFFFFFFFF) >> b1)
                elif hash_id == 6:
                    p1 = (k * s1) & 0xFFFFFFFF
                    p2 = (k * s2) & 0xFFFFFFFF
                    v1 = (((p1 ^ (p1 >> b2)) * s4) & 0xFFFFFFFF) >> b1
                    v2 = b2_base + ((((p2 ^ (p2 >> b3)) * s5) & 0xFFFFFFFF) >> b1)
                else:
                    v1 = ((_rotr32((k * s1) & 0xFFFFFFFF, b2) * s4) & 0xFFFFFFFF) >> b1
                    v2 = b2_base + (
                        ((_rotr32((k * s2) & 0xFFFFFFFF, b3) * s5) & 0xFFFFFFFF) >> b1
                    )

            if v1 == v2:
                self_loop = True
                break
            edge_xor[idx] = v1 ^ v2
            xor_edge[v1] ^= idx
            degree[v1] += 1
            xor_edge[v2] ^= idx
            degree[v2] += 1

        if self_loop:
            continue

        queue = [v for v, d in enumerate(degree) if d == 1]
        q_head = 0
        peel_edges: list[int] = []
        peel_verts: list[int] = []
        while q_head < len(queue):
            cv = queue[q_head]
            q_head += 1
            if degree[cv] != 1:
                continue
            e_idx = xor_edge[cv]
            ov = edge_xor[e_idx] ^ cv
            peel_edges.append(e_idx)
            peel_verts.append(cv)
            degree[cv] = 0
            xor_edge[ov] ^= e_idx
            degree[ov] -= 1
            if degree[ov] == 1:
                queue.append(ov)

        if len(peel_edges) != n:
            continue

        assigned = [0] * num_vertices
        visited = [False] * num_vertices
        for e_idx, cv in zip(reversed(peel_edges), reversed(peel_verts), strict=True):
            ov = edge_xor[e_idx] ^ cv
            if not visited[ov]:
                assigned[ov] = 0
                visited[ov] = True
            assigned[cv] = (e_idx - assigned[ov]) & index_mask
            visited[cv] = True

        return _serialize_chm01_bundle(
            hash_function_id=hash_id,
            flags=eff_flags,
            key_size_bytes=4,
            original_key_size_bytes=4,
            assigned_elem_bytes=2 if assigned16 else 4,
            number_of_keys=n,
            number_of_elements=num_vertices,
            bank1_elements=bank1,
            bank2_elements=bank2,
            hash_mask=hash_mask,
            index_mask=index_mask,
            seeds=(s1, s2, s3, s4, s5),
            solve_attempts=attempt + 1,
            downsize_bitmap=0,
            table_values=assigned,
            keys_values=keys32 if include_keys else None,
        )

    raise RuntimeError(
        f"Chm01 solve budget ({max_attempts} attempts) exhausted for {n} keys."
    )


_HIGH_ATTEMPT_WASM_HASHES = frozenset(
    {
        GoodHashFunction.MultiplyShiftR,
        GoodHashFunction.MultiplyShiftRX,
        GoodHashFunction.Mulshrolate2RX,
        GoodHashFunction.Mulshrolate4RX,
    }
)


def default_wasm_max_solve_attempts(hash_function: GoodHashFunction) -> int:
    """Return the default Chm01 attempt limit, 512 for XorShift hashes or 4096."""
    return 4096 if hash_function in _HIGH_ATTEMPT_WASM_HASHES else 512


def pack_wasm_bundle(
    input_path: Path,
    *,
    algorithm: WasmAlgorithmMode = "chm01",
    hash_function: GoodHashFunction = GoodHashFunction.XorShiftMultiplyRX,
    layout: WasmLayoutMode = "fastrange",
    key_size_bytes: Literal[4, 8] | None = None,
    include_keys: bool = True,
    max_solve_attempts: int | None = None,
    rng_seed: int = 12345,
) -> bytes:
    """Pack a key file or generated C++ header into a .phwasm1 bundle.

    Raw keys are solved with Node.js and ``perfecthash-core.wasm`` when both
    are available. Otherwise a Python solver handles 32-bit Chm01 tables. A
    directory uses its first ``*_CppHeaderOnly.hpp`` file by name. An existing
    bundle is validated and copied. Solver options apply only to raw keys.

    Args:
        input_path: Key file, header, ``PerfectHashCreate`` output directory or
            existing bundle.
        algorithm: ``chm01`` or ``compact_pilot``.
        hash_function: Chm01 hash function.
        layout: ``fastrange``, ``fastrange_skew``, ``classic`` or ``bipartite``.
        key_size_bytes: Input width, 4 or 8. ``None`` detects it.
        include_keys: Embed the original keys. ``False`` also strips them from
            an existing bundle.
        max_solve_attempts: Attempt limit. ``None`` uses the hash default.
        rng_seed: Starting seed for a repeatable search.

    Returns:
        The bundle bytes, ready to write to a file.

    Raises:
        FileNotFoundError: The input path does not exist.
        ValueError: The input is malformed or unsupported.
        RuntimeError: Solving fails or the input needs the WASM solver.
    """
    effective_attempts = (
        max_solve_attempts
        if max_solve_attempts is not None
        else default_wasm_max_solve_attempts(hash_function)
    )
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_dir():
        headers = sorted(input_path.glob("*_CppHeaderOnly.hpp"))
        if not headers:
            msg = (
                f"Directory {input_path} does not contain a *_CppHeaderOnly.hpp "
                "artifact from PerfectHashCreate."
            )
            raise ValueError(msg)
        return pack_wasm_bundle_from_cpp_header(headers[0], include_keys=include_keys)

    if input_path.name.endswith(".hpp"):
        return pack_wasm_bundle_from_cpp_header(input_path, include_keys=include_keys)

    if input_path.suffix.lower() in {".phwasm", ".phwasm1"}:
        raw = input_path.read_bytes()
        inspect_wasm_bundle(raw)
        if not include_keys:
            return _strip_embedded_keys_from_bundle(raw)
        return raw

    keys, width = load_keys_file(input_path, key_size_bytes=key_size_bytes)
    hash_id = _HASH_TO_ID[hash_function]
    flags = _LAYOUT_FLAGS[layout] if algorithm == "chm01" else 0

    runtime = _find_core_wasm_and_node()
    if runtime is not None:
        core_wasm, node_bin = runtime
        with tempfile.TemporaryDirectory(prefix="ph-wasm-pack-") as tmp:
            work = Path(tmp)
            keys_bin = work / "keys.bin"
            script = work / "pack.mjs"
            out_bundle = work / "out.phwasm"
            fmt = f"<{len(keys)}{'Q' if width == 8 else 'I'}"
            keys_bin.write_bytes(struct.pack(fmt, *keys))
            script.write_text(_NODE_PACK_SCRIPT, encoding="utf-8")
            cfg = json.dumps(
                {
                    "algorithm": algorithm,
                    "count": len(keys),
                    "width": width,
                    "hashId": hash_id,
                    "flags": flags,
                    "maxAttempts": effective_attempts,
                    "seed": str(rng_seed & 0xFFFFFFFFFFFFFFFF),
                    "includeKeys": include_keys,
                }
            )
            res = subprocess.run(
                [
                    node_bin,
                    str(script),
                    str(core_wasm),
                    str(keys_bin),
                    cfg,
                    str(out_bundle),
                ],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                detail = res.stderr.strip() or f"exit code {res.returncode}"
                raise RuntimeError(f"Failed packing WASM table: {detail}")
            return out_bundle.read_bytes()

    if algorithm != "chm01" or width != 4:
        raise RuntimeError(
            "CompactPilot and 64-bit WASM bundle solving require Node.js and "
            "perfecthash-core.wasm (set PH_WASM_CORE_PATH or run "
            "`uv run ph dev build-wasm` in a source checkout)."
        )
    return _solve_chm01_pure_python(
        keys,
        hash_id=hash_id,
        flags=flags,
        max_attempts=effective_attempts,
        rng_seed=rng_seed,
        include_keys=include_keys,
    )


def emit_esm_loader_snippet(bundle_filename: str) -> str:
    """Return an ES module that loads the named bundle through the hosted SDK."""
    return f"""// Auto-generated by `ph wasm pack --emit-mjs`
const DEFAULT_SDK_URL = "https://perfecthash.trent.me/assets/wasm/perfecthash-wasm.mjs";
const DEFAULT_CORE_URL = "https://perfecthash.trent.me/assets/wasm/perfecthash-core.wasm";

export async function loadPackedTable(options = {{}}) {{
  const sdkUrl = options.sdkUrl || DEFAULT_SDK_URL;
  const {{
    PerfectHashWasmEngine,
    compileRawDogWasmJit,
    readTableDescriptor,
  }} = await import(sdkUrl);
  const coreWasmUrl = options.coreWasmUrl || DEFAULT_CORE_URL;
  const bundleUrl =
    options.bundleUrl || new URL({json.dumps("./" + bundle_filename)}, import.meta.url);

  const engine = await PerfectHashWasmEngine.create({{ coreWasmSource: coreWasmUrl }});
  const resp = await fetch(bundleUrl);
  if (!resp.ok) {{
    throw new Error(`Failed loading ${{bundleUrl}}: HTTP ${{resp.status}}`);
  }}
  const bundleBytes = new Uint8Array(await resp.arrayBuffer());
  const ptr = engine.E.PhWasmAlloc(bundleBytes.byteLength, 16);
  if (!ptr) {{
    throw new Error("Out of WASM memory allocating bundle buffer.");
  }}
  new Uint8Array(engine.memory.buffer, ptr, bundleBytes.byteLength).set(bundleBytes);
  const outDescPtr = engine.E.PhWasmAlloc(8, 8);
  const status = engine.E.PhWasmLoadBundle(ptr, bundleBytes.byteLength, outDescPtr, 0);
  if (status !== 0) {{
    throw new Error(`PhWasmLoadBundle failed with status ${{status}}`);
  }}
  const descPtr = new DataView(engine.memory.buffer).getUint32(outDescPtr, true);
  const descriptor = readTableDescriptor(engine.memory.buffer, descPtr);
  const jit =
    descriptor.algorithmId === 1
      ? compileRawDogWasmJit(descriptor, engine.memory)
      : null;

  const lookup = jit
    ? descriptor.originalKeySizeInBytes === 8
      ? (key) => jit.exports.lookup(BigInt(key)) >>> 0
      : (key) => jit.exports.lookup(key >>> 0) >>> 0
    : descriptor.originalKeySizeInBytes === 8
      ? (key) => engine.E.PhWasmLookup64(descPtr, BigInt(key)) >>> 0
      : (key) => engine.E.PhWasmLookup32(descPtr, key >>> 0) >>> 0;

  function lookupBatch32(keysUint32, outUint32 = new Uint32Array(keysUint32.length)) {{
    for (let i = 0; i < keysUint32.length; i++) {{
      outUint32[i] = lookup(keysUint32[i]);
    }}
    return outUint32;
  }}

  function lookupBatch64(
    keys64,
    outUint32 = new Uint32Array(keys64.length)
  ) {{
    for (let i = 0; i < keys64.length; i++) {{
      outUint32[i] = lookup(keys64[i]);
    }}
    return outUint32;
  }}

  return {{
    descriptor,
    lookup,
    lookupBatch32,
    lookupBatch64,
    engine,
    jit,
  }};
}}
"""
