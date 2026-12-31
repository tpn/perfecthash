#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Assemble reusable benchmark PTX and package the source with its native cubin."""

import argparse
import re
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path


def precompile(source, output, ptxas):
    output = output.resolve()
    if output.exists() and not output.is_file():
        raise ValueError("Expected a regular file for the package")
    if output.exists() and source.samefile(output):
        raise ValueError("Choose different paths for source and output")
    with source.open("rb") as stream:
        ptx = stream.read(1024 * 1024 + 1)
    target = re.search(rb"^\.target (sm_[0-9]+)\r?$", ptx, re.MULTILINE)
    if not target or len(ptx) > 1024 * 1024:
        raise ValueError("Expected benchmark PTX with a numeric SM target")
    # Assemble exactly the bytes recorded in this package, even if the
    # benchmark replaces its --source-out file during compilation.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "lookup.ptx"
        path.write_bytes(ptx)
        native = path.with_suffix(".cubin")
        subprocess.run(
            [ptxas, "-arch=" + target[1].decode("ascii"), path, "-o", native],
            check=True,
        )
        with native.open("rb") as stream:
            cubin = stream.read(16 * 1024 * 1024 + 1)
    if not cubin.startswith(b"\x7fELF") or not 64 <= len(cubin) <= 16 * 1024 * 1024:
        raise ValueError("Invalid ptxas output")
    payload = ptx + cubin
    header = struct.pack(
        "<8sIII", b"PHCUBIN1", len(ptx), len(cubin), zlib.crc32(payload)
    )
    # Replace the output only once the complete package is on disk.
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "lookup.phcubin"
        staged.write_bytes(header + payload)
        if output.exists():
            staged.chmod(output.stat().st_mode & 0o777)
        staged.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--ptxas", default="ptxas")
    args = parser.parse_args()
    try:
        precompile(args.source, args.output, args.ptxas)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
