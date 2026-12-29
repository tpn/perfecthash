# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""PE32+ x64 and ARM64 exception ranges, exports and loaded image bases."""

from __future__ import annotations

import ctypes as ct
import struct
import sys
from bisect import bisect_right
from collections.abc import Callable
from mmap import mmap
from operator import itemgetter
from pathlib import Path


def _contains(ranges: list[tuple[int, int]], rva: int, size: int) -> bool:
    i = bisect_right(ranges, rva, key=itemgetter(0))
    return size > 0 and i > 0 and rva + size <= ranges[i - 1][1]


class _HybridFunctions(dict[int, tuple[int, str]]):
    """Apply the code map even to later PDB assignments in symbols._read_table."""

    def __init__(self, ranges: list[tuple[int, int]]) -> None:
        super().__init__()
        self._ranges = ranges

    def __setitem__(self, rva: int, function: tuple[int, str]) -> None:
        # Older native resolvers also return x64 thunks. Unknown-size exports
        # and PDB symbols get a 16-byte sampling range, never a patch size.
        if _contains(self._ranges, rva, function[0] or 16):
            super().__setitem__(rva, function)


def _x64_windows() -> bool:
    if sys.platform != "win32":
        return False
    # Query the host even when the interpreter itself runs under emulation.
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ct.c_void_p
    kernel.IsWow64Process2.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
    guest, native = ct.c_uint16(), ct.c_uint16()
    if not kernel.IsWow64Process2(
        kernel.GetCurrentProcess(), ct.byref(guest), ct.byref(native)
    ):
        raise ct.WinError(ct.get_last_error())
    return native.value == 0x8664


def _chpe_v2(
    data: mmap,
    base: int,
    config: tuple[int, int],
    offset: Callable[[int, int], int],
) -> tuple[int, int, list[tuple[int, int]]] | None:
    # ARM64EC and ARM64X present an AMD64 header. Only CHPEMetadataPointer
    # is a VA. The code map and extra runtime function table use RVAs.
    rva, size = config
    if not rva or size < 208:
        return None
    (pointer,) = struct.unpack_from("<Q", data, offset(rva, 208) + 200)
    if not pointer or _x64_windows():
        return None
    version, code_map, count, table, length = struct.unpack_from(
        "<III52xII", data, offset(pointer - base, 72)
    )
    if (
        version != 2
        or not code_map
        or not count
        or not table
        or not length
        or length % 8
    ):
        return None

    pos = offset(code_map, count * 8)
    ranges = []
    previous_end = 0
    for tagged, span in sorted(struct.iter_unpack("<II", data[pos : pos + count * 8])):
        start = tagged & ~3
        if start < previous_end:
            raise ValueError("overlapping CHPE code ranges")
        previous_end = start + span
        if tagged & 3 in (0, 1):  # ARM64 and ARM64EC, excluding AMD64 thunks
            ranges.append((start, previous_end))
    return table, length, ranges


class PeImage:
    def __init__(self, data: mmap, *, headers_only: bool = False) -> None:
        (nt,) = struct.unpack_from("<I", data, 60)
        magic, machine, count, stamp, length, kind = struct.unpack_from(
            "<4sHHI8xH2xH", data, nt
        )
        if magic != b"PE\0\0" or machine not in (0x8664, 0xAA64) or kind != 0x20B:
            raise ValueError("expected an x64 or ARM64 PE32+ image")
        self.target_arch = 2 if machine == 0xAA64 else 1
        optional = nt + 24
        (self.base,) = struct.unpack_from("<Q", data, optional + 24)
        (self.size,) = struct.unpack_from("<I", data, optional + 56)
        self.build_id = f"{stamp:08x}-{self.size:08x}"
        (directories,) = struct.unpack_from("<I", data, optional + 108)
        if length < 112 + 8 * directories:
            raise ValueError("invalid PE directory count")

        sections: list[tuple[int, int, int]] = []
        code: list[tuple[int, int]] = []
        for i in range(count):
            virtual, rva, size, raw, flags = struct.unpack_from(
                "<IIII12xI", data, optional + length + 40 * i + 8
            )
            end = rva + min(virtual or size, size)
            if end > self.size or raw + size > len(data):
                raise ValueError("invalid PE section size")
            sections.append((rva, end, raw))
            if flags & 0x20000000:  # IMAGE_SCN_MEM_EXECUTE
                code.append((rva, end))

        def directory(index: int) -> tuple[int, int]:
            if index >= directories:
                return 0, 0
            start, length = struct.unpack_from("<II", data, optional + 112 + 8 * index)
            return start, length

        def offset(addr: int, length: int) -> int:
            for start, end, raw in sections:
                if start <= addr and addr + length <= end:
                    return raw + addr - start
            raise ValueError(f"unmapped PE table at RVA {addr:#x}")

        pdata, size = directory(3)
        hybrid = (
            _chpe_v2(data, self.base, directory(10), offset)
            if machine == 0x8664
            else None
        )
        if hybrid:
            self.target_arch = 2
            pdata, size, ranges = hybrid
            code = [
                (max(lo, start), min(hi, end))
                for start, end in ranges
                for lo, hi in code
                if lo < end and start < hi
            ]
        self.code_ranges = sorted(code)
        self.functions: dict[int, tuple[int, str]] = (
            _HybridFunctions(self.code_ranges) if hybrid else {}
        )
        if headers_only:
            # Process discovery needs the architecture, not every function.
            if hybrid:
                offset(pdata, size)
            return
        if size:
            pos = offset(pdata, size)
            entries = data[pos : pos + size]
            if self.target_arch == 2:
                for begin, unwind in struct.iter_unpack("<II", entries):
                    flag = unwind & 3
                    if flag in (1, 2):  # Packed function or fragment
                        length = ((unwind >> 2) & 0x7FF) * 4
                    elif flag == 0 and unwind and self.is_code_rva(begin, 4):
                        try:
                            xdata = offset(unwind, 4)
                        except ValueError:
                            # A bad .xdata pointer invalidates just this entry.
                            continue
                        (header,) = struct.unpack_from("<I", data, xdata)
                        length = (header & 0x3FFFF) * 4
                    else:
                        continue
                    if self.is_code_rva(begin, length):
                        self.functions[begin] = length, ""
            else:
                for begin, end in struct.iter_unpack("<II4x", entries):
                    if self.is_code_rva(begin, end - begin):
                        self.functions[begin] = end - begin, ""

        exports, size = directory(0)
        if not size:
            return
        if size < 40:
            raise ValueError("truncated PE export directory")
        total, named, table, pointers, ordinals = struct.unpack_from(
            "<IIIII", data, offset(exports, 40) + 20
        )
        names: dict[int, str] = {}
        if named:
            ptr = offset(pointers, named * 4)
            ords = offset(ordinals, named * 2)
            for i in range(named):
                (ordinal,) = struct.unpack_from("<H", data, ords + i * 2)
                (rva,) = struct.unpack_from("<I", data, ptr + i * 4)
                start = offset(rva, 1)
                end = data.find(b"\0", start)
                if end < 0 or ordinal >= total:
                    raise ValueError("invalid PE export name or ordinal")
                names.setdefault(ordinal, data[start:end].decode("ascii", "replace"))
        if total:
            pos = offset(table, total * 4)
            for i in range(total):
                (addr,) = struct.unpack_from("<I", data, pos + 4 * i)
                # Ignore data exports and forwarder strings.
                if not addr or exports <= addr < exports + size:
                    continue
                if self.is_code_rva(addr):
                    # The export table gives an address but no function size.
                    length, name = self.functions.get(addr, (0, ""))
                    self.functions[addr] = length, names.get(i, name)

    def is_code_rva(self, rva: int, size: int = 1) -> bool:
        """Require the entire span to belong to one executable code range."""
        return _contains(self.code_ranges, rva, size)

    def load_base(self, start: int, offset: int) -> int:
        # Toolhelp provides the actual ASLR image base.
        return start


def loaded_images(pid: int) -> tuple[tuple[Path, int], ...]:
    if sys.platform != "win32":
        raise OSError("Toolhelp requires Windows")

    class Module(ct.Structure):
        _fields_ = [
            ("size", ct.c_uint32),
            ("ids_and_counts", ct.c_uint32 * 4),
            ("base", ct.c_void_p),
            ("length", ct.c_uint32),
            ("handle", ct.c_void_p),
            ("name", ct.c_wchar * 256),
            ("path", ct.c_wchar * 260),
        ]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateToolhelp32Snapshot
    create.argtypes = [ct.c_uint32, ct.c_uint32]
    create.restype = ct.c_void_p
    first, advance = kernel.Module32FirstW, kernel.Module32NextW
    for function in first, advance:
        function.argtypes = [ct.c_void_p, ct.POINTER(Module)]
        function.restype = ct.c_int
    kernel.CloseHandle.argtypes = [ct.c_void_p]
    for _ in range(8):
        handle = create(8, pid)  # TH32CS_SNAPMODULE
        if handle != ct.c_void_p(-1).value:
            break
        if ct.get_last_error() != 24:  # ERROR_BAD_LENGTH during loader changes
            raise ct.WinError(ct.get_last_error())
    else:
        raise ct.WinError(ct.get_last_error())

    try:
        entry = Module()
        entry.size = ct.sizeof(entry)
        images = []
        if not first(handle, ct.byref(entry)):
            raise ct.WinError(ct.get_last_error())
        while True:
            if entry.base:
                images.append((Path(entry.path), int(entry.base)))
            if not advance(handle, ct.byref(entry)):
                if ct.get_last_error() != 18:  # ERROR_NO_MORE_FILES
                    raise ct.WinError(ct.get_last_error())
                break
        return tuple(images)
    finally:
        kernel.CloseHandle(handle)
