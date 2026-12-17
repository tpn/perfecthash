# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Write synthetic IPv4, IPv6 and flow rule keys in network byte order."""

import argparse
import errno
import os
import stat
import struct
from contextlib import contextmanager, suppress
from pathlib import Path

from fixture_files import directory_handle, directory_mask, new_files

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


@contextmanager
def bound_directory(fd):
    # Relative creates, links and cleanup must stay in the directory
    # we opened even if its original name is replaced while generating.
    bound = Path(f"/proc/self/fd/{fd}")
    if bound.is_dir() and os.path.samestat(bound.stat(), os.fstat(fd)):
        yield bound
        return
    # Portable fallback for this single-threaded CLI without procfs.
    # Saving an execute-only working directory needs search access.
    # Prefer a descriptor so renames are safe.
    search = getattr(os, "O_SEARCH", getattr(os, "O_PATH", None))
    if search is None:
        previous = os.getcwd()
        os.fchdir(fd)
        try:
            yield Path(".")
        finally:
            os.chdir(previous)
    else:
        previous = os.open(".", search | os.O_DIRECTORY)
        try:
            os.fchdir(fd)
            try:
                yield Path(".")
            finally:
                os.fchdir(previous)
        finally:
            os.close(previous)


def has_default_acl(fd):
    if not hasattr(os, "listxattr"):
        return False
    try:
        return "system.posix_acl_default" in os.listxattr(fd)
    except OSError as error:
        if error.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
        return False


@contextmanager
def output_directory(path):
    with directory_mask() as mask:
        path.mkdir()
    created = path.lstat()
    try:
        if os.name != "posix":
            yield path
            return
        with directory_handle(path, created) as fd:
            mode = stat.S_IMODE(created.st_mode)
            # An inherited Linux default ACL supersedes umask at mkdir.
            if mask & 0o700 and has_default_acl(fd):
                mask = 0
            requested = mode & ~(mask & 0o700)
            writable = mode | 0o700
            if requested != writable:
                # A nonmember may lose inherited setgid on chmod. Detect
                # this before publishing anything into the directory.
                os.fchmod(fd, writable)
                if stat.S_IMODE(os.fstat(fd).st_mode) != writable:
                    raise PermissionError("cannot preserve inherited setgid")
            try:
                with bound_directory(fd) as bound:
                    yield bound
            finally:
                if requested != writable:
                    os.fchmod(fd, requested)
                    if stat.S_IMODE(os.fstat(fd).st_mode) != requested:
                        raise PermissionError("cannot restore output directory mode")
            if not os.path.samestat(created, path.lstat()):
                raise OSError("output directory changed")
    except BaseException:
        with suppress(OSError):
            if os.path.samestat(created, path.lstat()):
                path.rmdir()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=5_000_000)
    args = parser.parse_args()
    if not 1 <= args.count <= 1 << 32:
        parser.error("count must be in [1, 2**32]")
    with output_directory(args.output) as output:
        names = ("ipv4.bin", "flows.bin", "host128.bin", "flow128.bin")
        paths = [output / name for name in names]
        with new_files(*paths) as (ips, flows, hosts, tenants):
            for index in range(args.count):
                ip, flow = keys(index)
                host, tenant_flow = wide_keys(index, flow)
                ips.write(ip)
                flows.write(flow)
                hosts.write(host)
                tenants.write(tenant_flow)


if __name__ == "__main__":
    main()
