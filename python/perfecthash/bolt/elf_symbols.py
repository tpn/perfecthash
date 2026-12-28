# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Read link-time function addresses without demangling or loading the ELF."""

from __future__ import annotations

import mmap
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_SECTION = struct.Struct("<IIQQQQIIQQ")
_SYMBOL = struct.Struct("<IBBHQQ")


@dataclass(frozen=True, slots=True)
class Symbol:
    name: str
    va: int
    size: int
    bolt_name: str


def read_symbols(binary: Path) -> tuple[Symbol, ...]:
    with (
        binary.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as image,
    ):
        return _functions(image)


def _functions(image: mmap.mmap) -> tuple[Symbol, ...]:
    if len(image) < 64 or image[:7] != b"\x7fELF\x02\x01\x01":
        raise ValueError("expected little-endian ELF64")
    if struct.unpack_from("<H", image, 16)[0] not in (2, 3):
        raise ValueError("expected an executable or shared object")
    offset = struct.unpack_from("<Q", image, 40)[0]
    stride, count = struct.unpack_from("<HH", image, 58)
    if not offset or stride != _SECTION.size or offset + stride > len(image):
        raise ValueError("missing ELF section table")
    if not count:
        count = _SECTION.unpack_from(image, offset)[5]
    if offset + count * stride > len(image):
        raise ValueError("truncated ELF section table")
    sections = [_SECTION.unpack_from(image, offset + i * stride) for i in range(count)]
    # Prefer .symtab over .dynsym so exported symbols aren't counted twice.
    table = next((s for kind in (2, 11) for s in sections if s[1] == kind), None)
    if not table or table[6] >= count or table[9] != _SYMBOL.size:
        raise ValueError("missing or invalid ELF symbol table")
    strings = sections[table[6]]
    start, length = strings[4:6]
    end = start + length
    pos, size = table[4:6]
    if (
        strings[1] != 3
        or end > len(image)
        or pos + size > len(image)
        or size % _SYMBOL.size
    ):
        raise ValueError("invalid ELF symbol or string table")
    entries: list[tuple[int, str, int, bool, int]] = []
    for at in range(pos, pos + size, _SYMBOL.size):
        index, info, _, section, va, size = _SYMBOL.unpack_from(image, at)
        if (
            info & 15 not in (2, 10)
            or not index
            or not 0 < section < count
            or sections[section][2] & 6 != 6
        ):
            continue
        stop = image.find(b"\0", start + index, end)
        if stop < 0:
            raise ValueError("invalid ELF symbol name")
        name = image[start + index : stop].decode()
        if not name or "\n" in name or "\r" in name:
            raise ValueError("invalid ELF function name")
        section_end = sections[section][3] + sections[section][5]
        if sections[section][3] <= va < section_end:
            entries.append((va, name, size, info >> 4 == 0, section_end))

    # BOLT numbers every local in address order starting at one, even
    # when the name is unique. Count aliases before selecting one per VA.
    entries.sort(key=lambda entry: entry[0])
    serial: Counter[str] = Counter()
    functions: dict[int, Symbol] = {}
    for i, (va, name, size, local, end) in enumerate(entries):
        unique = name
        if local:
            serial[name] += 1
            unique = f"{name}/{serial[name]}"
        if not size:
            if i + 1 < len(entries):
                end = min(end, entries[i + 1][0])
            size = max(1, end - va)
        previous = functions.get(va)
        if previous is None or previous.size < size:
            functions[va] = Symbol(name, va, size, unique)
    if not functions:
        raise ValueError("no ELF function symbols found, use an unstripped binary")
    return tuple(functions.values())
