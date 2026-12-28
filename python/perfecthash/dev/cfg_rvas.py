# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Convert the GuardCF table in a local PE image into a PerfectHash key set."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG = 10
IMAGE_GUARD_CF_INSTRUMENTED = 0x00000100
IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_MASK = 0xF0000000
OutputFormat = Literal["hex", "dec", "keys", "json"]


class NoGuardTable(ValueError):
    """The image has no populated, instrumented GuardCF table."""


@dataclass(frozen=True)
class GuardTable:
    pe_format: str
    image_base: int
    guard_flags: int
    entry_stride: int
    raw_count: int
    rvas: list[int]

    def encode(self, fmt: OutputFormat) -> bytes:
        if fmt == "keys":
            return struct.pack(f"<{len(self.rvas)}I", *self.rvas)
        if fmt == "json":
            metadata = {
                **vars(self),
                "count": len(self.rvas),
                "min_rva": self.rvas[0],
                "max_rva": self.rvas[-1],
            }
            return (json.dumps(metadata, indent=2) + "\n").encode("ascii")
        spec = "#010x" if fmt == "hex" else "d"
        return "".join(f"{rva:{spec}}\n" for rva in self.rvas).encode("ascii")


def parse_guard_table(image: bytes) -> GuardTable:
    """Read the PE file layout without loading or executing the image."""
    if len(image) < 64 or image[:2] != b"MZ":
        raise ValueError("Missing DOS header")
    (pe,) = struct.unpack_from("<I", image, 0x3C)
    if pe < 64 or pe + 24 > len(image) or image[pe : pe + 4] != b"PE\0\0":
        raise ValueError("Invalid PE header offset or signature")

    machine, sections, opt_size = struct.unpack_from("<HH12xH", image, pe + 4)
    opt = pe + 24
    section_table = opt + opt_size
    if not machine or not sections or opt_size < 2:
        raise ValueError("Invalid COFF header")
    if section_table + sections * 40 > len(image):
        raise ValueError("Truncated optional header or section table")

    # Offsets from the optional header and IMAGE_LOAD_CONFIG_DIRECTORY,
    # respectively. Only the table VA and count widen in the GuardCF triple.
    (magic,) = struct.unpack_from("<H", image, opt)
    if magic == 0x10B:
        pe_format, base_offset, dirs, guard_offset, word = "PE32", 28, 96, 80, "I"
    elif magic == 0x20B:
        pe_format, base_offset, dirs, guard_offset, word = "PE32+", 24, 112, 128, "Q"
    else:
        raise ValueError("Unknown PE optional header magic")
    if opt_size < dirs:
        raise ValueError("Truncated PE optional header")
    (base,) = struct.unpack_from("<" + word, image, opt + base_offset)
    (num_dirs,) = struct.unpack_from("<I", image, opt + dirs - 4)
    if not base or base % 65536 or dirs + num_dirs * 8 > opt_size:
        raise ValueError("Invalid image base or data directory count")
    if num_dirs <= IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG:
        raise NoGuardTable("Missing load configuration directory")
    config_rva, config_size = struct.unpack_from(
        "<II", image, opt + dirs + 8 * IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG
    )
    fields = struct.Struct("<" + word * 2 + "I")
    required = guard_offset + fields.size
    if not config_rva or config_size < required:
        raise NoGuardTable("No GuardCF fields in the load configuration")

    # The directory and the table can reside in different sections. Only the
    # file-backed portion of each section has bytes available for extraction.
    spans: list[tuple[int, int, int]] = []
    for index in range(sections):
        rva, size, raw = struct.unpack_from(
            "<III", image, section_table + index * 40 + 12
        )
        if size and (not raw or raw + size > len(image)):
            raise ValueError("Invalid PE section range")
        spans.append((rva, size, raw))

    def file_offset(rva: int, size: int) -> int:
        for start, available, raw in spans:
            delta = rva - start
            if delta >= 0 and delta + size <= available:
                return raw + delta
        raise ValueError("RVA range outside PE section data")

    config = file_offset(config_rva, required)
    (declared_size,) = struct.unpack_from("<I", image, config)
    if declared_size < required:
        raise NoGuardTable("Load configuration predates GuardCF")
    table_va, count, flags = fields.unpack_from(image, config + guard_offset)
    if not flags & IMAGE_GUARD_CF_INSTRUMENTED or not count or not table_va:
        raise NoGuardTable("No instrumented GuardCF function table")
    stride = 4 + ((flags & IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_MASK) >> 28)
    table = file_offset(table_va - base, count * stride)
    entries = memoryview(image)[table : table + count * stride]
    keys = {rva for (rva,) in struct.iter_unpack(f"<I{stride - 4}x", entries)}
    return GuardTable(pe_format, base, flags, stride, count, sorted(keys))


def scan(input_dir: Path, output_dir: Path) -> dict[str, int]:
    """Write one sorted, unique little-endian uint32 key file per usable image."""
    output_dir.mkdir(parents=True, exist_ok=True)
    invalid = non_cf = 0
    written: set[Path] = set()
    for path in sorted(input_dir.rglob("*")):
        if path.suffix.lower() not in {".dll", ".exe", ".sys"} or not path.is_file():
            continue
        try:
            table = parse_guard_table(path.read_bytes())
        except NoGuardTable:
            non_cf += 1
            continue
        except ValueError:
            invalid += 1
            continue
        suffix = f"-{len(table.rvas)}.keys"
        output = output_dir / f"{path.stem}{suffix}"
        # Disambiguate equal stems/counts from different subdirectories.
        serial = 1
        while output in written:
            serial += 1
            output = output_dir / f"{path.stem}-{serial}{suffix}"
        output.write_bytes(table.encode("keys"))
        written.add(output)
    return {
        "scanned": len(written) + invalid + non_cf,
        "written": len(written),
        "skipped": invalid + non_cf,
        "invalid": invalid,
        "non_cf": non_cf,
    }
