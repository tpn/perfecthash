# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Wall-clock thread IP sampling with Windows Process Snapshotting.

Each sample includes waiting threads. Windows owns thread suspension and
resumption, so interruption of the sampler cannot strand a suspended thread.
"""

from __future__ import annotations

import ctypes as ct
import struct
import sys
import sysconfig
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from mmap import ACCESS_READ, mmap

from ._pe import PeImage

_PROCESS_QUERY_INFORMATION = 0x0400
_SYNCHRONIZE = 0x100000
_MACHINE_AMD64 = 0x8664
_MACHINE_ARM64 = 0xAA64
_PROCESS_MACHINE_TYPE_INFO = 9
_MACHINE_ATTRIBUTE_USER_ENABLED = 1
_PSS_CAPTURE_THREADS = 0x80
_PSS_CAPTURE_THREAD_CONTEXT = 0x100
_PSS_WALK_THREADS = 3
_CONTEXT_CONTROL_AMD64 = 0x100001
_CONTEXT_CONTROL_ARM64 = 0x400001
_RIP_OFFSET = 248  # offsetof(CONTEXT, Rip) in the x64 Windows SDK
_PC_OFFSET = 264  # offsetof(CONTEXT, Pc) on ARM64
_ERROR_NO_MORE_ITEMS = 259
_ERROR_NOT_FOUND = 1168


class EmulatedX64Error(ValueError):
    """The target runs x64 code under emulation on ARM64 Windows."""


class _MachineInfo(ct.Structure):
    _fields_ = [
        ("process_machine", ct.c_uint16),
        ("reserved", ct.c_uint16),
        ("machine_attributes", ct.c_uint32),
    ]


class _ThreadEntry(ct.Structure):
    # Win64 PSS_THREAD_ENTRY, through the context pointer. The prefix includes
    # thread identity, priority, timing and system call information.
    _fields_ = [
        ("prefix", ct.c_ubyte * 104),
        ("flags", ct.c_uint32),
        ("suspend_count", ct.c_uint16),
        ("context_size", ct.c_uint16),
        ("context", ct.c_void_p),
    ]

    def ip(self, offset: int = _RIP_OFFSET) -> int:
        if self.flags & 1 or not self.context or self.context_size < offset + 8:
            return 0
        return int(ct.c_uint64.from_address(self.context + offset).value)


def _check(status: int) -> None:
    if status:
        if sys.platform == "win32":
            raise ct.WinError(status)
        raise OSError(status, "process snapshot failed")


@dataclass(frozen=True, slots=True)
class Process:
    """Borrow the same process handle across discovery and serial sampling."""

    _kernel: ct.CDLL
    _handle: int
    context_flags: int = _CONTEXT_CONTROL_AMD64
    ip_offset: int = _RIP_OFFSET

    @property
    def target_arch(self) -> int:
        return 2 if self.context_flags == _CONTEXT_CONTROL_ARM64 else 1

    def creation_time(self) -> int:
        """Return the creation FILETIME to distinguish reused process IDs."""
        times = (ct.c_uint64 * 4)()
        if not self._kernel.GetProcessTimes(
            self._handle, *(ct.byref(times, i * 8) for i in range(4))
        ):
            raise OSError("cannot read target process creation time")
        return int(times[0])

    def alive(self, timeout_ms: int = 0) -> bool:
        status = self._kernel.WaitForSingleObject(self._handle, timeout_ms)
        if status == 258:  # WAIT_TIMEOUT
            return True
        if status != 0:
            raise OSError("cannot wait on the target process")
        return False

    def snapshot(self) -> tuple[int, ...]:
        kernel = self._kernel
        handle = ct.c_void_p()
        marker = ct.c_void_p()
        status = kernel.PssCaptureSnapshot(
            self._handle,
            _PSS_CAPTURE_THREADS | _PSS_CAPTURE_THREAD_CONTEXT,
            self.context_flags,
            ct.byref(handle),
        )
        if status and not self.alive():
            return ()
        _check(status)
        try:
            _check(kernel.PssWalkMarkerCreate(None, ct.byref(marker)))
            try:
                entry = _ThreadEntry()
                ips: list[int] = []
                while True:
                    status = kernel.PssWalkSnapshot(
                        handle,
                        _PSS_WALK_THREADS,
                        marker,
                        ct.byref(entry),
                        ct.sizeof(entry),
                    )
                    # The last thread can exit before the snapshot is taken.
                    if status == _ERROR_NOT_FOUND and not self.alive():
                        return ()
                    if status == _ERROR_NO_MORE_ITEMS:
                        return tuple(ips)
                    _check(status)
                    if ip := entry.ip(self.ip_offset):
                        ips.append(ip)
            finally:
                _check(kernel.PssWalkMarkerFree(marker))
        finally:
            # The snapshot descriptor belongs to the caller, even for a
            # remote target.
            _check(kernel.PssFreeSnapshot(kernel.GetCurrentProcess(), handle))


def _has_arm64_code(kernel: ct.CDLL, handle: int) -> bool:
    # On some Windows 11 builds UserEnabled is set for both ARM64EC and
    # emulated x64. Check the main image without walking its function table.
    path = ct.create_unicode_buffer(32768)
    length = ct.c_uint32(len(path))
    if not kernel.QueryFullProcessImageNameW(handle, 0, path, ct.byref(length)):
        raise OSError("cannot query target process image")
    with (
        open(path.value, "rb") as file,
        mmap(file.fileno(), 0, access=ACCESS_READ) as data,
    ):
        try:
            image = PeImage(data, headers_only=True)
        except struct.error as error:
            raise ValueError("invalid process image") from error
    return image.target_arch == 2 and bool(image.code_ranges)


@contextmanager
def open_process(pid: int) -> Iterator[Process]:
    """Open a native x64, ARM64 or ARM64EC target without debug privileges."""
    if not 0 < pid <= 0xFFFFFFFF:
        raise ValueError("invalid PID")
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        raise OSError("thread snapshots require 64-bit Windows")

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    ptr, word = ct.c_void_p, ct.c_uint32

    def bind(name: str, *args: type, result: type = ct.c_uint32) -> None:
        function = getattr(kernel, name)
        function.argtypes = list(args)
        function.restype = result

    bind("OpenProcess", word, word, word, result=ptr)
    bind("CloseHandle", ptr)
    bind("IsWow64Process2", ptr, ptr, ptr)
    bind("GetProcessInformation", ptr, word, ptr, word)
    bind("QueryFullProcessImageNameW", ptr, word, ptr, ptr)
    bind("WaitForSingleObject", ptr, word)
    bind("GetProcessTimes", ptr, ptr, ptr, ptr, ptr)
    bind("GetCurrentProcess", result=ptr)
    bind("PssCaptureSnapshot", ptr, word, word, ptr)
    bind("PssWalkMarkerCreate", ptr, ptr)
    bind("PssWalkSnapshot", ptr, word, ptr, ptr, word)
    bind("PssWalkMarkerFree", ptr)
    bind("PssFreeSnapshot", ptr, ptr)

    handle = kernel.OpenProcess(_PROCESS_QUERY_INFORMATION | _SYNCHRONIZE, False, pid)
    if not handle:
        raise ct.WinError(ct.get_last_error())
    try:
        guest, native = ct.c_uint16(), ct.c_uint16()
        if not kernel.IsWow64Process2(handle, ct.byref(guest), ct.byref(native)):
            raise ct.WinError(ct.get_last_error())
        if native.value == _MACHINE_ARM64:
            # PSS uses the caller's CONTEXT layout. An emulated x64
            # interpreter gets no usable PCs with ARM64 control flags.
            if sysconfig.get_platform() != "win-arm64":
                raise ValueError("ARM64 thread snapshots require native ARM64 Python")
            required = "thread snapshots require a native ARM64 or ARM64EC target"
            if guest.value:
                raise ValueError(required)
            info = _MachineInfo()
            if not kernel.GetProcessInformation(
                handle, _PROCESS_MACHINE_TYPE_INFO, ct.byref(info), ct.sizeof(info)
            ):
                raise ct.WinError(ct.get_last_error())
            if info.process_machine != _MACHINE_ARM64 and (
                not info.machine_attributes & _MACHINE_ATTRIBUTE_USER_ENABLED
                or not _has_arm64_code(kernel, handle)
            ):
                if info.process_machine == _MACHINE_AMD64:
                    raise EmulatedX64Error(required)
                raise ValueError(required)
            context_flags, ip_offset = _CONTEXT_CONTROL_ARM64, _PC_OFFSET
        elif native.value == _MACHINE_AMD64 and not guest.value:
            context_flags, ip_offset = _CONTEXT_CONTROL_AMD64, _RIP_OFFSET
        else:
            raise ValueError("thread snapshots require a native x64 target")
        yield Process(kernel, handle, context_flags, ip_offset)
    finally:
        kernel.CloseHandle(handle)
