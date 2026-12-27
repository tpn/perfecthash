#!/usr/bin/env python3
# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

"""Extract return PCs for -pg -mfentry or entries for -finstrument-functions."""

import argparse
import hashlib
import json
import re
import struct
import subprocess
from pathlib import Path


def digest(image):
    result = hashlib.sha256()
    with image.open("rb") as binary:
        while block := binary.read(1 << 20):
            result.update(block)
    return result.hexdigest()


def fentry(image):
    # Use decoded instruction boundaries. The call can follow endbr64 and
    # occupies 5 (PLT) or 6 (GOT or relaxed GOT) bytes. The hook sees its end.
    call = re.compile(
        rb"^\s*([\da-f]+):\s+((?:e8|ff 15|67 e8)(?: [\da-f]{2}){4})"
        rb"\s+(?:addr32\s+)?callq?\s+.*<__fentry__(?:@[^>]*)?>"
    )
    sites = {}
    name = ""
    with subprocess.Popen(
        ["objdump", "-dC", image], stdout=subprocess.PIPE
    ) as disassembler:
        for line in disassembler.stdout:
            if line.endswith(b">:\n"):
                name = line.partition(b" <")[2][:-3].decode("utf-8", "replace")
            elif b"__fentry__" in line and (match := call.match(line)):
                pc = int(match[1], 16) + len(match[2].split())
                sites[pc] = name or f"return_{pc:x}"
        if disassembler.wait():
            raise ValueError("objdump failed")
    return sites


def functions(image, macho):
    # An upper bound, including linked but uninstrumented text symbols. Keep
    # local functions and collapse aliases. Inlined hook targets need symbols.
    base = 0
    if macho:
        loads = subprocess.check_output(["otool", "-l", image], text=True)
        text = re.search(r"segname __TEXT\s+vmaddr (0x\w+)", loads)
        if not text:
            raise ValueError("missing Mach-O __TEXT segment")
        base = int(text[1], 16)
    names = subprocess.check_output(["nm", "-nC", image], text=True, errors="replace")
    result = {}
    for line in names.splitlines():
        fields = line.split(maxsplit=2)
        if len(fields) == 3 and fields[1] in ("t", "T", "W"):
            result[int(fields[0], 16) - base] = fields[2]
    return result


def extract(image, directory, mode, cxxfilt=None):
    for target in ("image.keys", "symbols.json", "image.sha256"):
        output = directory / target
        if output.exists() and image.samefile(output):
            raise ValueError("input image aliases an output")
    with image.open("rb") as stream:
        header = stream.read(20)
    macho = header.startswith(b"\xcf\xfa\xed\xfe")
    if not macho and not header.startswith(b"\x7fELF\x02\x01"):
        raise ValueError("expected little-endian ELF64 or thin Mach-O 64")
    if mode == "fentry":
        if macho or header[18:20] != b"\x3e\x00":
            raise ValueError("fentry requires x86-64 ELF")
        symbols = fentry(image)
    else:
        symbols = functions(image, macho)
    if not symbols or min(symbols) < 0 or max(symbols) >= 2**32:
        raise ValueError("expected a nonempty uint32 RVA domain")
    if cxxfilt:
        # Some binutils versions leave newer C++ template encodings intact.
        missing = [key for key, name in symbols.items() if name.startswith("_Z")]
        if missing:
            text = "\n".join(symbols[key] for key in missing) + "\n"
            names = subprocess.check_output(
                [cxxfilt], input=text, text=True
            ).splitlines()
            if len(names) != len(missing):
                raise ValueError("unexpected demangler output")
            for i, key in enumerate(missing):
                symbols[key] = names[i]
    keys = sorted(symbols)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "image.keys").write_bytes(struct.pack(f"<{len(keys)}I", *keys))
    (directory / "symbols.json").write_text(json.dumps(symbols), encoding="utf-8")
    (directory / "image.sha256").write_text(digest(image) + "\n")
    print(f"Extracted {len(keys)} keys")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", choices=["fentry", "functions"], default="fentry")
    parser.add_argument(
        "--cxxfilt", help="optional llvm-cxxfilt for remaining C++ names"
    )
    args = parser.parse_args()
    try:
        extract(args.image.resolve(), args.directory, args.mode, args.cxxfilt)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
