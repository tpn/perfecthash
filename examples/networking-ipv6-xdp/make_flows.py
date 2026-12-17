# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Write synthetic IPv4 /32 and five-tuple rule keys in network byte order."""

import argparse
import struct
from pathlib import Path

from fixture_files import ensure_owner_access, new_files

MASK = (1 << 32) - 1
FLOW = struct.Struct(">IIHHB")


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=5_000_000)
    args = parser.parse_args()
    if not 1 <= args.count <= 1 << 32:
        parser.error("count must be in [1, 2**32]")
    args.output.mkdir()
    try:
        mode = ensure_owner_access(args.output)
        try:
            paths = args.output / "ipv4.bin", args.output / "flows.bin"
            with new_files(*paths) as (ips, flows):
                for index in range(args.count):
                    ip, flow = keys(index)
                    ips.write(ip)
                    flows.write(flow)
        finally:
            if mode is not None:
                args.output.chmod(mode)
    except BaseException:
        # Never remove files belonging to another writer.
        try:
            args.output.rmdir()
        except OSError:
            pass
        raise


if __name__ == "__main__":
    main()
