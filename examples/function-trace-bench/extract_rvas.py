#!/usr/bin/env python3
# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Extract function addresses or return-IP-minus-five keys for entry hooks."""

import argparse
import json
import re
import shutil
import struct
import subprocess
from bisect import bisect_right
from itertools import combinations
from pathlib import Path


def tool_output(tool, *args):
    return subprocess.check_output([tool, *args], text=True, errors="replace")


def elf_metadata(data, image, tool, hook_rva=None):
    """Read ELF64 PT_LOAD base, STT_FUNC symbols and __fentry__ GOT slots."""
    if data[4:6] != b"\x02\x01":
        raise ValueError("expected little-endian ELF64")
    (offset,) = struct.unpack_from("<Q", data, 32)
    stride, count = struct.unpack_from("<HH", data, 54)
    segments = [
        struct.unpack_from("<I12xQ", data, offset + i * stride) for i in range(count)
    ]
    base = min(va for kind, va in segments if kind == 1)  # PT_LOAD
    flags = ["-t"]
    if any(kind == 2 for kind, _ in segments):  # PT_DYNAMIC
        flags += ["-T", "-R"]
    names = {}
    got = set()
    relative = {}
    for line in tool_output(tool, *flags, image).splitlines():
        fields = line.split()
        if not fields or not re.fullmatch(r"[\da-fA-F]+", fields[0]):
            continue
        va = int(fields[0], 16)
        if (
            len(fields) >= 5
            and set(fields[1:3]) & {"F", "DF"}
            and "*UND*" not in fields
            and "*ABS*" not in fields
            and va >= base
        ):
            names[va] = fields[-1]
        if (
            len(fields) >= 3
            and fields[1] == "R_X86_64_GLOB_DAT"
            and fields[2].split("@")[0] == "__fentry__"
        ):
            got.add(va)
        # An unrelaxed indirect call to a hidden hook has a local GOT slot.
        if len(fields) >= 3 and fields[1] == "R_X86_64_RELATIVE":
            addend = fields[2].removeprefix("*ABS*+")
            if re.fullmatch(r"0x[0-9a-fA-F]+", addend):
                relative[va] = int(addend, 16)
    for slot, target in relative.items():
        if hook_rva is not None:
            match = target == base + hook_rva
        else:
            match = names.get(target) == "__fentry__"
        if match:
            got.add(slot)
    return base, names, got


def macho_functions(data, image):
    """The dladdr base of a thin Mach-O image is its mapped __TEXT header."""
    (count,) = struct.unpack_from("<I", data, 16)
    offset = 32
    for _ in range(count):
        cmd, size = struct.unpack_from("<II", data, offset)
        if cmd == 0x19 and data[offset + 8 : offset + 15] == b"__TEXT\0":
            (base,) = struct.unpack_from("<Q", data, offset + 24)
            rows = tool_output("nm", "-n", image)
            return {
                int(addr, 16) - base: name
                for addr, name in re.findall(
                    r"^([\da-fA-F]+)\s+[Tt]\s+(\S+)", rows, re.M
                )
            }
        offset += size
    raise ValueError("missing Mach-O __TEXT segment")


class PeImage:
    """PE32+ export and Guard CF tables. File offsets differ from RVAs."""

    def __init__(self, data):
        self.data = data
        (start,) = struct.unpack_from("<I", data, 60)
        magic, self.machine, count, length, kind = struct.unpack_from(
            "<4sHH12xH2xH", data, start
        )
        if magic != b"PE\0\0" or kind != 0x20B:
            raise ValueError("expected PE32+")
        optional = start + 24
        (self.base,) = struct.unpack_from("<Q", data, optional + 24)
        self.directories = optional + 112
        (self.directory_count,) = struct.unpack_from("<I", data, optional + 108)
        self.sections = [
            struct.unpack_from("<III", data, optional + length + 40 * i + 12)
            for i in range(count)
        ]

    def offset(self, rva):
        for va, size, raw in self.sections:
            if va <= rva < va + size:
                return raw + rva - va
        raise ValueError(f"unmapped PE RVA {rva:#x}")

    def directory(self, index):
        if index >= self.directory_count:
            return 0, 0
        return struct.unpack_from("<II", self.data, self.directories + 8 * index)

    def exports(self):
        rva, size = self.directory(0)
        if not rva:
            return {}
        count, addresses, names, ordinals = struct.unpack_from(
            "<IIII", self.data, self.offset(rva) + 24
        )
        result = {}
        for i in range(count):
            (ordinal,) = struct.unpack_from(
                "<H", self.data, self.offset(ordinals) + 2 * i
            )
            entry = self.offset(addresses) + 4 * ordinal
            (addr,) = struct.unpack_from("<I", self.data, entry)
            if rva <= addr < rva + size:  # Export forwarder string.
                continue
            (name,) = struct.unpack_from("<I", self.data, self.offset(names) + 4 * i)
            start = self.offset(name)
            end = self.data.index(0, start)
            result[self.base + addr] = self.data[start:end].decode("ascii", "replace")
        return result

    def boundary_calls(self, targets):
        # A disassembler can fall out of sync on inline jump tables. Probe
        # known instruction boundaries in the x64 exception directory too.
        # A leaf without its own .pdata record can start at the preceding end.
        rva, size = self.directory(3)
        if not size:
            return
        table = self.offset(rva)
        for pos in range(table, table + size, 12):
            begin, end, unwind = struct.unpack_from("<III", self.data, pos)
            if not unwind or unwind & 1:  # Skip padding and indirect entries.
                continue
            length = self.data[self.offset(unwind) + 1]  # UNWIND_INFO.SizeOfProlog
            start = self.offset(begin)
            for site in (begin, begin + length, end):
                offset = start + site - begin
                if self.data[offset : offset + 1] == b"\xe8":
                    (rel,) = struct.unpack_from("<i", self.data, offset + 1)
                    if self.base + site + 5 + rel in targets:
                        yield site

    def cfg(self):
        rva, size = self.directory(10)  # IMAGE_LOAD_CONFIG_DIRECTORY64
        if size < 148:
            raise ValueError("no Guard CF metadata")
        table, count, flags = struct.unpack_from(
            "<QQI", self.data, self.offset(rva) + 128
        )
        if not table or not count or not (flags & 0x400):
            raise ValueError("missing Guard CF function table")
        start = self.offset(table - self.base)
        stride = 4 + (flags >> 28)  # Optional per-function metadata bytes.
        for i in range(count):
            (addr,) = struct.unpack_from("<I", self.data, start + i * stride)
            yield addr


# Decode disassembled calls only, never search for E8 in arbitrary data.
CALL = re.compile(
    r"^\s*([\da-f]+):\s+((?:67\s+e8|e8|ff\s+15)(?:\s+[\da-f]{2}){4})"
    r"\s+(?:addr32\s+)?callq?\s+",
    re.I,
)


def call_sites(lines, base, targets, got):
    for line in lines:
        match = CALL.match(line)
        if not match:
            continue
        raw = bytes.fromhex(match[2])
        end = int(match[1], 16) + len(raw)
        target = end + int.from_bytes(raw[-4:], "little", signed=True)
        if raw[0] == 0xFF:
            found = target in got
        else:
            found = target in targets or "<__fentry__@plt>" in line
        if found:
            # Even a six-byte GCC call (addr32 prefix or GOT indirection)
            # has a key of return RIP - 5, just like the assembly hook.
            yield end - 5 - base


def extract(image, mode, hook_rva=None, map_file=None, objdump=None):
    image = Path(image).resolve()
    data = image.read_bytes()
    tool = objdump or shutil.which("llvm-objdump") or "objdump"
    if data.startswith(b"\xcf\xfa\xed\xfe") and mode == "functions":
        return macho_functions(data, image)
    if data.startswith(b"\x7fELF") and mode in ("functions", "fentry"):
        base, names, got = elf_metadata(data, image, tool, hook_rva)
        if mode == "functions":
            return {va - base: name for va, name in names.items()}
        if struct.unpack_from("<H", data, 18)[0] != 62:
            raise ValueError("fentry needs x86-64")
        hook = "__fentry__"
    elif data.startswith(b"MZ") and mode in ("penter", "cfg"):
        pe = PeImage(data)
        base, names, got = pe.base, pe.exports(), set()
        if map_file:
            # MSVC /MAP public and static rows contain section:offset, name, VA.
            rows = Path(map_file).read_text(errors="replace")
            for name, addr in re.findall(
                r"^\s*[\da-f]+:[\da-f]+\s+(\S+)\s+([\da-f]{8,16})\s+f\b",
                rows,
                re.M | re.I,
            ):
                names[int(addr, 16)] = name
        if mode == "cfg":
            return {rva: names.get(base + rva, f"rva_{rva:x}") for rva in pe.cfg()}
        if pe.machine != 0x8664:
            raise ValueError("penter needs x86-64")
        hook = "_penter"
        if not objdump and shutil.which("dumpbin"):
            tool = "dumpbin"
    else:
        raise ValueError("mode incompatible with image format")

    targets = {addr for addr, name in names.items() if name == hook}
    if hook_rva is not None:
        targets = {base + hook_rva}
    if mode == "penter" and not targets:
        raise ValueError("export _penter or specify --map or --hook-rva")
    flag = "/DISASM:BYTES" if Path(tool).stem.lower() == "dumpbin" else "-d"
    sites = set(pe.boundary_calls(targets)) if mode == "penter" else set()
    with subprocess.Popen(
        [tool, flag, image], stdout=subprocess.PIPE, text=True, errors="replace"
    ) as proc:
        sites.update(call_sites(proc.stdout, base, targets, got))
        if proc.wait():
            raise ValueError("disassembler failed")
    result = {}
    addresses = sorted(names)
    for rva in sites:
        index = bisect_right(addresses, base + rva) - 1
        # /Gh can follow a long prologue. The linker map includes static
        # functions too, so use the preceding function row when available.
        if index >= 0 and (
            (mode == "penter" and map_file) or base + rva - addresses[index] < 16
        ):
            result[rva] = names[addresses[index]]
        else:
            result[rva] = f"rva_{rva:x}"
    return result


def write_outputs(symbols, keys_file, symbols_file):
    if not symbols:
        raise ValueError("no matching addresses")
    ordered = dict(sorted(symbols.items()))
    if min(ordered) < 0 or max(ordered) > 0xFFFFFFFF:
        raise ValueError("RVA outside uint32 range")
    keys_file.write_bytes(struct.pack(f"<{len(ordered)}I", *ordered))
    symbols_file.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--mode", choices=["fentry", "penter", "functions", "cfg"], required=True
    )
    parser.add_argument("--hook-rva", type=lambda value: int(value, 0))
    parser.add_argument("--map", type=Path, help="MSVC linker map")
    parser.add_argument("--objdump", help="path to objdump, llvm-objdump or dumpbin")
    parser.add_argument("--keys", type=Path, required=True)
    parser.add_argument("--symbols", type=Path, required=True)
    args = parser.parse_args()
    try:
        files = [args.image, args.keys, args.symbols]
        if args.map:
            files.append(args.map)
        if len({path.resolve() for path in files}) != len(files) or any(
            a.exists() and b.exists() and a.samefile(b)
            for a, b in combinations(files, 2)
        ):
            parser.error("input and output paths must be distinct")
        symbols = extract(args.image, args.mode, args.hook_rva, args.map, args.objdump)
        write_outputs(symbols, args.keys, args.symbols)
    except (OSError, ValueError, struct.error, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
