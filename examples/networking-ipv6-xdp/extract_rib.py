# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Extract unique unicast networks from a TABLE_DUMP_V2 RouteViews RIB."""

import argparse
import bz2
import collections
import csv
import struct
import sys
from pathlib import Path

from fixture_files import new_files

HEADER = struct.Struct(">IHHI")


def networks(stream, version):
    """Return canonical (length byte, big-endian network) records.

    Only the AFI-specific unicast subtypes in RFC 6396 section 4.3.2 are
    supported. Do not silently drop routes in other MRT formats.
    """
    result = set()
    while header := stream.read(HEADER.size):
        if len(header) != HEADER.size:
            raise ValueError("short MRT header")
        _, kind, subtype, size = HEADER.unpack(header)
        if kind != 13 or subtype not in (1, 2, 4) or size > 16 * 1024**2:
            raise ValueError("unsupported MRT record or oversized body")
        data = stream.read(size)
        if len(data) != size:
            raise ValueError("short MRT record")
        if subtype == 1:
            continue
        width = 4 if subtype == 2 else 16
        if size < 7 or data[4] > 8 * width:
            raise ValueError("invalid prefix length")
        length = data[4]
        end = 5 + (length + 7) // 8
        if end + 2 > size:
            raise ValueError("short prefix")
        count = int.from_bytes(data[end:end + 2], "big")
        offset = end + 2
        for _ in range(count):
            if offset + 8 > size:
                raise ValueError("short RIB entry")
            offset += 8 + struct.unpack_from(">H", data, offset + 6)[0]
        if offset != size:
            raise ValueError("inconsistent RIB attribute size")
        if not count or width != (4 if version == 4 else 16):
            continue
        prefix = bytearray(data[4:end])
        if length % 8:
            prefix[-1] &= 256 - (1 << (8 - length % 8))
        result.add(bytes(prefix).ljust(width + 1, b"\0"))
    if not result:
        raise ValueError("no unicast networks for requested family")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=int, choices=(4, 6))
    parser.add_argument("rib", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with bz2.open(args.rib) as stream:
        records = networks(stream, args.version)
    with new_files(args.output) as (output,):
        output.writelines(sorted(records))
    counts = collections.Counter(record[0] for record in records)
    ranked = sorted((n for n in counts if n <= 64), key=lambda n: (-counts[n], n))
    lanes = {length: i for i, length in enumerate(ranked[:16])}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("family", "length", "networks", "lane"))
    for length in sorted(counts):
        writer.writerow((args.version, length, counts[length], lanes.get(length, "")))


if __name__ == "__main__":
    main()
