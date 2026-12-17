# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Write synthetic IPv4, IPv6 and flow rule keys in network byte order."""

import argparse
import ctypes
import errno
import os
import secrets
import stat
import struct
import sys
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

from fixture_files import directory_handle, directory_mask

MASK = (1 << 32) - 1
MASK64 = (1 << 64) - 1
FLOW = struct.Struct(">IIHHB")
HOST = struct.Struct(">QQ")


def permute(value):
    """Each xor-shift and odd multiplication is invertible on 32 bits."""
    value = ((value ^ (value >> 16)) * 0x7FEB352D) & MASK
    value = ((value ^ (value >> 15)) * 0x846CA68B) & MASK
    return value ^ (value >> 16)


def keys(index):
    word = permute(index)
    # The pair of ports is unique, including for repeated address pairs.
    # A rule changed only in the protocol field is a guaranteed near miss.
    src = 0x0A000000 | (permute(index % 65536) & 0xFFFFFF)
    dst = 0xC0000200 | (index % 251 + 1)
    flow = FLOW.pack(src, dst, word >> 16, word & 0xFFFF, 6 if index & 1 else 17)
    return word.to_bytes(4, "big"), flow


def splitmix64(index):
    word = (index + 0x9E3779B97F4A7C15) & MASK64
    word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & MASK64
    return word ^ (word >> 31)


def wide_keys(index, flow):
    # Sixteen hosts share each /64 within 2001:db8::/32. The second
    # 128-bit key prepends a 24-bit tenant to the original 104-bit tuple.
    network = 0x20010DB800000000 | permute(index >> 4)
    tenant = permute(index >> 12) & 0xFFFFFF
    return HOST.pack(network, splitmix64(index)), tenant.to_bytes(3, "big") + flow


def publish(parent, source, target):
    # Like the string-prefix example, require an exclusive rename.
    # Ordinary POSIX rename can replace an existing empty directory.
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rename, exclusive = libc.renameat2, 1  # RENAME_NOREPLACE
    elif sys.platform == "darwin" and hasattr(libc, "renameatx_np"):
        rename, exclusive = libc.renameatx_np, 4  # RENAME_EXCL
    else:
        raise OSError(errno.ENOSYS, "exclusive directory rename unavailable")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                       ctypes.c_char_p, ctypes.c_uint]
    if rename(parent, os.fsencode(source), parent, os.fsencode(target), exclusive):
        return ctypes.get_errno()
    return 0


def intended_mode(fd, mode, mask):
    # A default ACL can override the umask. If we needed a temporary
    # owner mask, measure the effective owner bits inside the staging
    # directory, which inherits the same default ACL. The original
    # mask is already restored.
    if not mode & mask & 0o700:
        return mode
    if not sys.platform.startswith("linux"):
        return mode & ~(mask & 0o700)
    os.mkdir(".mode", dir_fd=fd)
    try:
        owner = os.stat(".mode", dir_fd=fd, follow_symlinks=False).st_mode
        return (mode & ~0o700) | (owner & 0o700)
    finally:
        os.rmdir(".mode", dir_fd=fd)


@contextmanager
def output_directory(path, names=()):
    """Expose the complete set only after all writes and closes succeed."""
    stage = ".flows-" + secrets.token_hex(12)
    if os.path.lexists(path):
        raise FileExistsError(path)
    if os.name == "nt":
        # A Windows rename already rejects an existing destination.
        temporary = path.with_name(stage)
        temporary.mkdir()
        try:
            yield temporary
            temporary.rename(path)
        except BaseException:
            for name in names:
                with suppress(OSError):
                    (temporary / name).unlink()
            with suppress(OSError):
                temporary.rmdir()
            raise
        return

    access = getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
    parent = os.open(path.parent, access | os.O_DIRECTORY)
    try:
        # On Linux an O_PATH handle can repair a directory even when
        # owner read is denied. Let mkdir apply both ACL and umask
        # directly so no extended attribute enumeration is required.
        if (sys.platform.startswith("linux") and hasattr(os, "O_PATH") and
                os.path.isdir("/proc/self/fd")):
            os.mkdir(stage, dir_fd=parent)
            mask = 0
        else:
            with directory_mask(search_only=hasattr(os, "O_PATH")) as mask:
                os.mkdir(stage, dir_fd=parent)
        created = os.stat(stage, dir_fd=parent, follow_symlinks=False)
        try:
            with directory_handle(stage, created, parent) as fd:
                mode = stat.S_IMODE(created.st_mode)
                writable = mode | 0o300
                if mode != writable:
                    os.fchmod(fd, writable)
                    if stat.S_IMODE(os.fstat(fd).st_mode) != writable:
                        raise PermissionError("cannot preserve inherited setgid")
                requested = intended_mode(fd, mode, mask)
                attempted = False
                try:
                    yield fd
                    if requested != writable:
                        os.fchmod(fd, requested)
                        if stat.S_IMODE(os.fstat(fd).st_mode) != requested:
                            raise PermissionError("cannot restore output directory mode")
                    current = os.stat(stage, dir_fd=parent, follow_symlinks=False)
                    if not os.path.samestat(created, current):
                        raise OSError("staging directory changed")
                    if not os.path.samestat(os.fstat(parent), path.parent.stat()):
                        raise OSError("output parent changed")
                    attempted = True
                    error = publish(parent, stage, path.name)
                    if error:
                        # A rejected rename has a known outcome, unlike
                        # an interrupt between the call and its return.
                        attempted = False
                        raise OSError(error, os.strerror(error), str(path))
                    if not os.path.samestat(created, path.lstat()):
                        raise OSError("output directory changed")
                except BaseException:
                    # The rename can succeed just before Ctrl-C. The
                    # handle would then point into the published set.
                    # Until then, cleanup can still use the descriptor if
                    # access to the parent has been revoked.
                    try:
                        current = os.stat(stage, dir_fd=parent, follow_symlinks=False)
                    except PermissionError:
                        private = not attempted
                    except OSError:
                        private = False
                    else:
                        private = os.path.samestat(created, current)
                    if private:
                        if requested != writable:
                            with suppress(OSError):
                                os.fchmod(fd, writable)
                        for name in names:
                            with suppress(OSError):
                                os.unlink(name, dir_fd=fd)
                    raise
        except BaseException:
            with suppress(OSError):
                current = os.stat(stage, dir_fd=parent, follow_symlinks=False)
                if os.path.samestat(created, current):
                    os.rmdir(stage, dir_fd=parent)
            raise
    finally:
        os.close(parent)


@contextmanager
def rule_files(path, names):
    with output_directory(path, names) as stage, ExitStack() as opened:
        def create(name):
            if os.name == "nt":
                return (stage / name).open("xb")
            return open(name, "xb", opener=lambda item, flags:
                        os.open(item, flags, 0o666, dir_fd=stage))

        yield [opened.enter_context(create(name)) for name in names]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=5_000_000)
    args = parser.parse_args()
    if not 1 <= args.count <= 1 << 32:
        parser.error("count must be in [1, 2**32]")
    names = ("ipv4.bin", "flows.bin", "host128.bin", "flow128.bin")
    with rule_files(args.output, names) as (ips, flows, hosts, tenants):
        for index in range(args.count):
            ip, flow = keys(index)
            host, tenant_flow = wide_keys(index, flow)
            ips.write(ip)
            flows.write(flow)
            hosts.write(host)
            tenants.write(tenant_flow)


if __name__ == "__main__":
    main()
