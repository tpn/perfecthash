# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Write synthetic IPv4, IPv6 and flow rule keys in network byte order."""

import argparse
import os
import secrets
import stat
import struct
import sys
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

from fixture_files import (
    check_stage,
    cleanup_slot,
    directory_handle,
    directory_mask,
    rename_new,
    staging_area,
    windows_directory,
)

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


def publish(parent, source, target, destination, fd):
    # A cleanup operation may move the writer's staging name. Take
    # that name out of circulation, then check exactly what we claimed.
    # Only the writer should touch the claim inside the private directory.
    claimed = ".ready-" + secrets.token_hex(12)
    rename_new(parent, source, claimed)
    try:
        check_stage(parent, claimed, fd)
        rename_new(parent, claimed, target, destination)
    except BaseException:
        # Restore a displaced directory without overwriting anything.
        # If publication completed, the public name is never rolled back.
        with suppress(OSError):
            rename_new(parent, claimed, source)
        raise


def set_mode(fd, mode):
    os.fchmod(fd, mode)
    if stat.S_IMODE(os.fstat(fd).st_mode) != mode:
        raise PermissionError("cannot restore output directory mode")


@contextmanager
def output_directory(path, names=()):
    """Expose the complete set only after all writes and closes succeed."""
    if os.path.lexists(path):
        raise FileExistsError(path)
    if os.name == "nt":
        with windows_directory(path, ".flows-", names) as area:
            temporary, _, move = area
            yield temporary
            move()
        return

    stage = ".flows-" + secrets.token_hex(12)
    # A moved or replaced outer scratch name cannot redirect the source
    # of the final rename. Both ends use the original directory handles.
    with staging_area(path) as (_, handle, parent, _):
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
                with cleanup_slot(parent, stage, fd) as discard:
                    try:
                        yield fd
                        # Linux requires write permission to update ".."
                        # on a directory moving between parents. Check
                        # mode restoration before moving a read-only set.
                        moving = requested | stat.S_IWUSR
                        if requested != writable:
                            set_mode(fd, requested)
                            if moving != requested:
                                set_mode(fd, moving)
                        current = os.stat(stage, dir_fd=parent, follow_symlinks=False)
                        if not os.path.samestat(created, current):
                            raise OSError("staging directory changed")
                        handle.check(path)
                        try:
                            publish(parent, stage, path.name, handle.fd, fd)
                        finally:
                            if moving != requested:
                                set_mode(fd, requested)
                        handle.check(path)
                        if not os.path.samestat(created, path.lstat()):
                            raise OSError("output directory changed")
                    except BaseException:
                        with suppress(OSError):
                            discard(names, writable if requested != writable else None)
                        raise
        except BaseException:
            with suppress(OSError):
                current = os.stat(stage, dir_fd=parent, follow_symlinks=False)
                if os.path.samestat(created, current):
                    os.rmdir(stage, dir_fd=parent)
            raise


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
    parser.add_argument(
        "--count", type=int, default=5_000_000,
        help="rows per file, 1 through 2**32 (default 5000000). "
             "wide-check and emit-ipv4 accept only 2 through 5000000 rows.",
    )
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
