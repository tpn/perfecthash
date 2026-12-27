#!/usr/bin/env python3
# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Build an anonymous VA workspace from read-only x64 PE files."""

import argparse
import json
import random
import struct
import sys
from array import array
from mmap import ACCESS_READ, mmap
from pathlib import Path, PureWindowsPath


class Image:
    """Read file-backed sections. All addresses except the GFIDS pointer are RVAs."""

    def __init__(self, data):
        self.data = data
        (start,) = struct.unpack_from("<I", data, 60)
        signature, machine, count, length, magic = struct.unpack_from(
            "<4sHH12xH2xH", data, start
        )
        if (data[:2], signature, machine, magic) != (b"MZ", b"PE\0\0", 0x8664, 0x20B):
            raise ValueError("expected an AMD64 PE32+ image")
        optional = start + 24
        (self.base,) = struct.unpack_from("<Q", data, optional + 24)
        (self.size,) = struct.unpack_from("<I", data, optional + 56)
        (self.count,) = struct.unpack_from("<I", data, optional + 108)
        self.directories = optional + 112
        sections = optional + length
        if length < 112 + self.count * 8 or sections + count * 40 > len(data):
            raise ValueError("invalid PE header lengths")

        self.sections = []
        self.code = []
        for i in range(count):
            virtual, rva, size, raw, flags = struct.unpack_from(
                "<IIII12xI", data, sections + i * 40 + 8
            )
            end = rva + (virtual or size)
            if end > self.size or raw + size > len(data):
                raise ValueError("invalid PE section extent")
            backed = min(end, rva + size)
            self.sections.append((rva, backed, raw))
            if flags & 0x20000000:  # IMAGE_SCN_MEM_EXECUTE
                self.code.append((rva, backed))

    def read(self, rva, size):
        for begin, end, raw in self.sections:
            if begin <= rva and rva + size <= end:
                start = raw + rva - begin
                return self.data[start : start + size]
        raise ValueError(f"unmapped PE table at RVA {rva:#x}")

    def directory(self, index):
        if index >= self.count:
            return 0, 0
        return struct.unpack_from("<II", self.data, self.directories + index * 8)

    def executable(self, begin, end):
        return any(low <= begin < end <= high for low, high in self.code)

    def pdata(self):
        rva, size = self.directory(3)
        if size % 12:
            raise ValueError("partial x64 exception entry")
        if not size:
            return []
        ranges = []
        for begin, end, unwind in struct.iter_unpack("<III", self.read(rva, size)):
            if not (begin or end or unwind):
                continue
            if not self.executable(begin, end):
                raise ValueError("invalid x64 exception range")
            if ranges and ranges[-1] == (begin, end):
                continue
            if ranges and ranges[-1][1] > begin:
                raise ValueError("overlapping or unsorted x64 exception ranges")
            ranges.append((begin, end))
        return ranges

    def guard(self):
        # Record all executable GFIDS entries, including suppressed addresses.
        # These are profiling keys only. They imply no call permissions.
        rva, size = self.directory(10)
        if size < 148:
            return set()
        config = self.read(rva, 148)
        (length,) = struct.unpack_from("<I", config)
        table, count, flags = struct.unpack_from("<QQI", config, 128)
        if length < 148 or not flags & 0x400 or not count:
            return set()
        extra = flags >> 28
        records = self.read(table - self.base, count * (4 + extra))
        return {
            addr
            for (addr,) in struct.iter_unpack(f"<I{extra}x", records)
            if self.executable(addr, addr + 1)
        }

    def exports(self):
        # The address table includes ordinal-only exports and data symbols.
        rva, size = self.directory(0)
        if not size:
            return set()
        if size < 40:
            raise ValueError("short export directory")
        count, table = struct.unpack_from("<I4xI", self.read(rva, 40), 20)
        if not count:
            return set()
        return {
            addr
            for (addr,) in struct.iter_unpack("<I", self.read(table, count * 4))
            if addr and not rva <= addr < rva + size and self.executable(addr, addr + 1)
        }


def extract(path, source):
    with path.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as data:
        image = Image(data)
        ranges = image.pdata()
        guard = image.guard()
        exports = image.exports()
    entries = [begin for begin, end in ranges]
    counts = {"pdata": len(entries), "guard": len(guard), "exports": len(exports)}
    if source == "union":
        entries = sorted(guard.union(exports, entries))
    elif source != "pdata":
        entries = sorted(guard if source == "guard" else exports)
    return (
        image.base,
        image.size,
        array("I", entries),
        array("I", (value for pair in ranges for value in pair)),
        counts,
    )


def lines(path):
    return [s.strip() for s in path.read_text("utf-8-sig").splitlines() if s.strip()]


def load_map(path):
    bases = {}
    images = []
    for line in lines(path):
        value, name = line.split(maxsplit=1)
        key = PureWindowsPath(name).name.casefold()
        if key in bases:
            raise ValueError("ambiguous module basename")
        base = int(value, 16 if value.lower().startswith("0x") else 10)
        if not 0 < base < 1 << 64:
            raise ValueError("invalid load address")
        bases[key] = base
        images.append(Path(name))
    return bases, images


def place(modules, layout, seed):
    # Each sampled gap position is relative to free space only. Accumulating
    # image sizes separately keeps even the widest randomized images disjoint.
    if layout in ("aslr", "packed"):
        randomizer = random.Random(seed)
        randomizer.shuffle(modules)
        cursor = 0x700000000000
        alignment = 65536
        extents = [(m["size"] + alignment - 1) // alignment for m in modules]
        slots = (0x800000000000 - cursor) // alignment - sum(extents)
        if slots < len(modules):
            raise ValueError("workspace too large")
        if layout == "packed":
            offset = randomizer.randrange(slots // alignment + 1) * alignment
            offsets = [offset] * len(modules)
        else:
            offsets = sorted(randomizer.sample(range(slots), len(modules)))
        for index, module in enumerate(modules):
            module["base"] = cursor + offsets[index] * alignment
            cursor += extents[index] * alignment

    modules.sort(key=lambda m: m["base"])
    end = 0
    for module in modules:
        base = module["base"]
        if base <= 0 or base < end or base + module["size"] >= 1 << 64:
            raise ValueError("invalid or overlapping module bases")
        end = base + module["size"]


def little_endian(values):
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def workspace(args):
    paths = list(args.images)
    if args.image_list:
        paths.extend(map(Path, lines(args.image_list)))
    bases = {}
    layout = args.layout or "aslr"
    if args.bases:
        layout = "live"
        bases, images = load_map(args.bases)
        if not paths:
            paths = images
    if not paths or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("expected distinct image paths")

    modules = []
    summary = {
        "layout": layout,
        "source": args.source,
        "seed": args.seed,
        "keys": 0,
        "pdata": 0,
        "guard": 0,
        "exports": 0,
    }
    for index, path in enumerate(paths):
        base, size, keys, ranges, counts = extract(path, args.source)
        if args.bases:
            base = bases.pop(path.name.casefold(), None)
            if base is None:
                raise ValueError("missing or ambiguous load address")
        for key, count in counts.items():
            summary[key] += count
        if keys:
            summary["keys"] += len(keys)
            modules.append(
                {
                    "base": base,
                    "size": size,
                    "keys": keys,
                    "ranges": ranges,
                    "counts": dict(input=index, keys=len(keys), **counts),
                }
            )
    if not modules:
        raise ValueError("no keys for the selected source")
    place(modules, layout, args.seed)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use a fresh output directory")
    manifest = []
    with (output / "process-64.keys").open("wb") as process:
        for index, module in enumerate(modules):
            base = module["base"]
            manifest.append(f"{base} {module['size']} {index}\n")
            process.write(little_endian(array("Q", (base + r for r in module["keys"]))))
            for name in ("keys", "ranges"):
                (output / f"{index}.{name}").write_bytes(little_endian(module[name]))
    counts = [m["counts"] for m in modules]
    (output / "counts.json").write_text(json.dumps(counts) + "\n", encoding="ascii")
    (output / "modules.txt").write_text("".join(manifest), encoding="ascii")
    summary.update(modules=len(modules), skipped=len(paths) - len(modules))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*")
    parser.add_argument(
        "--images",
        dest="image_list",
        type=Path,
        help="UTF-8 list of image paths, one per line",
    )
    parser.add_argument("--output", required=True, type=Path, help="empty workspace")
    parser.add_argument(
        "--source", choices=("pdata", "guard", "exports", "union"), default="pdata"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--layout",
        choices=("aslr", "packed", "preferred"),
        help="simulated ASLR (default), packed, or preferred bases",
    )
    group.add_argument(
        "--bases",
        type=Path,
        help="UTF-8 load map, one decimal or 0x base then path per line",
    )
    parser.add_argument("--seed", type=int, default=42)
    try:
        print(json.dumps(workspace(parser.parse_args(argv))))
    except (OSError, ValueError, struct.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
