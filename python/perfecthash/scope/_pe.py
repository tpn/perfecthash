# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""PE32+ x64 exception ranges, exports and loaded image bases."""

from __future__ import annotations

import ctypes as ct
import struct
import sys
from mmap import mmap
from pathlib import Path


class PeImage:
    target_arch = 1

    def __init__(self, data: mmap) -> None:
        (nt,) = struct.unpack_from("<I", data, 60)
        magic, machine, count, stamp, length, kind = struct.unpack_from(
            "<4sHHI8xH2xH", data, nt
        )
        if (magic, machine, kind) != (b"PE\0\0", 0x8664, 0x20B):
            raise ValueError("expected an x64 PE32+ image")
        optional = nt + 24
        (self.base,) = struct.unpack_from("<Q", data, optional + 24)
        (self.size,) = struct.unpack_from("<I", data, optional + 56)
        self.build_id = f"{stamp:08x}-{self.size:08x}"
        (directories,) = struct.unpack_from("<I", data, optional + 108)
        if length < 112 + 8 * directories:
            raise ValueError("invalid PE directory count")

        sections: list[tuple[int, int, int]] = []
        code = []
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

        self.functions: dict[int, tuple[int, str]] = {}
        pdata, size = directory(3)
        if size:
            pos = offset(pdata, size)
            for begin, end in struct.iter_unpack("<II4x", data[pos : pos + size]):
                if any(lo <= begin < end <= hi for lo, hi in code):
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
                if any(lo <= addr < hi for lo, hi in code):
                    # The export table gives an address but no function size.
                    length, name = self.functions.get(addr, (0, ""))
                    self.functions[addr] = length, names.get(i, name)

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
