# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Read ELF64 entry points, load segments and GNU unwind information."""

from __future__ import annotations

import hashlib
import re
import shutil
import struct
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from mmap import PAGESIZE, mmap
from pathlib import Path

_PROGRAM = struct.Struct("<IIQQ8xQQ8x")
_SECTION = struct.Struct("<4xIQQQQI12xQ")
_SYMBOL = struct.Struct("<IBxHQQ")


def _gnu_build_id(data: mmap, start: int, end: int) -> str:
    while start + 12 <= end:
        name_size, size, kind = struct.unpack_from("<III", data, start)
        name = start + 12
        desc = name + ((name_size + 3) & ~3)
        if desc + size > end:
            break
        if kind == 3 and data[name : name + name_size] == b"GNU\0":
            return data[desc : desc + size].hex()
        start = desc + ((size + 3) & ~3)
    return ""


def _frames(
    path: Path, data: mmap, pos: int, va: int, size: int
) -> Iterator[tuple[int, int]]:
    # Linux linkers normally emit an indexed table of signed 32-bit
    # data-relative (initial PC, FDE) pairs. Verify each FDE's own
    # PC-relative address before using its size.
    if size >= 12 and data[pos : pos + 4] == b"\x01\x1b\x03\x3b":
        (count,) = struct.unpack_from("<I", data, pos + 8)
        if count <= (size - 12) // 8:
            table = data[pos + 12 : pos + 12 + count * 8]
            for pc, fde in struct.iter_unpack("<ii", table):
                if not 0 <= pos + fde <= len(data) - 16:
                    break
                delta, n = struct.unpack_from("<iI", data, pos + fde + 8)
                if fde + 8 + delta != pc:
                    break
                yield va + pc, n
            else:
                return
    # Other encodings and binaries without the optional search table.
    tool = shutil.which("readelf")
    if tool is None:
        return
    output = subprocess.run(
        [tool, "-wf", "-wN", "--", path.absolute()],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    for match in re.finditer(rb" FDE .*? pc=([0-9a-f]+)\.\.([0-9a-f]+)", output.stdout):
        entry = int(match[1], 16)
        yield entry, int(match[2], 16) - entry


@dataclass(frozen=True, slots=True)
class ElfLayout:
    """Executable segments needed to rebase a parsed image."""

    base: int
    code: tuple[tuple[int, int, int], ...]

    def load_base(self, start: int, offset: int) -> int | None:
        # A map gives the file offset of a page, not its link-time VA.
        # Match starts only. An isolated executable remap of a page from
        # the middle of a segment does not imply a second loaded image.
        for file_offset, va, _ in self.code:
            if (file_offset & -PAGESIZE) == offset:
                return start - va + file_offset - offset + self.base
        return None


class ElfImage:
    def __init__(self, path: Path, data: mmap) -> None:
        if data[:6] != b"\x7fELF\x02\x01":
            raise ValueError("expected a little-endian ELF64 or PE32+ image")
        kind, machine, ph, sh = struct.unpack_from("<HH12xQQ", data, 16)
        step, count, stride, sections = struct.unpack_from("<4H", data, 54)
        if (
            kind not in (2, 3)
            or step != _PROGRAM.size
            or (sections and stride != _SECTION.size)
        ):
            raise ValueError("invalid ELF64 image headers")
        self.target_arch = {62: 1, 183: 2}.get(machine, 0)
        self.build_id = ""
        code: list[tuple[int, int, int]] = []
        loads: list[tuple[int, int]] = []
        unwind = (0, 0, 0)
        for i in range(count):
            tag, flags, off, va, size, mem = _PROGRAM.unpack_from(data, ph + step * i)
            if off + size > len(data):
                raise ValueError("invalid ELF segment size")
            if tag == 1:  # PT_LOAD
                loads.append((va, va + mem))
                if flags & 1:  # PF_X
                    code.append((off, va, size))
            elif tag == 4 and not self.build_id:  # PT_NOTE
                self.build_id = _gnu_build_id(data, off, off + size)
            elif tag == 0x6474E550:  # PT_GNU_EH_FRAME
                unwind = off, va, size
        if not code:
            raise ValueError("no executable segments")
        self.base = min(start for start, _ in loads)
        self.layout = ElfLayout(self.base, tuple(code))
        self.size = max(end for _, end in loads) - self.base
        headers = [_SECTION.unpack_from(data, sh + stride * i) for i in range(sections)]
        self.functions: dict[int, tuple[int, str]] = {}
        for tag, _, _, pos, length, link, entsize in headers:
            if tag == 7 and not self.build_id:
                self.build_id = _gnu_build_id(data, pos, pos + length)
            if tag not in (2, 11) or entsize != _SYMBOL.size:
                continue
            _, _, _, names, n, _, _ = headers[link]
            if names + n > len(data) or pos + length > len(data):
                raise ValueError("invalid ELF symbol table size")
            for name, info, section, addr, size in _SYMBOL.iter_unpack(
                data[pos : pos + length]
            ):
                if (info & 15) not in (2, 10) or not 0 < section < sections:
                    continue
                if (
                    not headers[section][1] & 4
                    or not self.base <= addr < self.base + self.size
                ):
                    continue
                end = data.find(b"\0", names + name, names + n)
                if not 0 < name < n or end <= names + name or size >= 1 << 32:
                    continue
                symbol = data[names + name : end].decode("utf-8", "replace")
                rva = addr - self.base
                old_size, old_name = self.functions.get(rva, (0, ""))
                self.functions[rva] = old_size or size, old_name or symbol

        if not self.build_id:
            self.build_id = hashlib.sha256(data).hexdigest()
        # Even a populated .symtab can omit local functions after stripping.
        self.has_dwarf = False
        for pc, size in _frames(path, data, *unwind):
            if 0 < size < 1 << 32 and any(
                va <= pc and pc + size <= va + n for _, va, n in code
            ):
                self.has_dwarf = True
                rva = pc - self.base
                old_size, name = self.functions.get(rva, (0, ""))
                self.functions[rva] = old_size or size, name
