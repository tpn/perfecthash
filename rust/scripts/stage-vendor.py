#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: BSD-3-Clause

"""Stage the native sources from Git HEAD for a self-contained sys crate."""

import argparse
import io
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "rust/perfecthash-sys/vendor"
MARKER = ".perfecthash-source"

RNG = "src/PerfectHash/RngPhilox4x32.c"
PHILOX = "rust/perfecthash-sys/native/Philox.c"

# These files belong to the CLI and thread pools excluded by our CMake shim.
OMIT = {
    "Makefile_Makefile_RawCString.h",
    "no_sal2_CHeader_RawCString.h",
    "BS_thread_pool_light.hpp",
    "bsthreadpool.cpp",
    "thpool.c",
    "thpool.h",
}

# CMake checks source lists even for targets excluded from the default build.
# Keep their sources, but omit tests, CLI projects and preassembled JIT blobs.
SOURCES = [
    f":(exclude){RNG}",
    *[f":(exclude)src/PerfectHash/{name}" for name in sorted(OMIT)],
    "LICENSE",
    "CMakeLists.txt",
    "cmake/*.cmake",
    "cmake/*.cmake.in",
    "include/PerfectHash",
    "src/CMakeLists.txt",
    "src/PerfectHashVersion.rc",
    "src/PerfectHashAsm/CMakeLists.txt",
    "src/PerfectHash/CMakeLists.txt",
    "src/PerfectHash/*_x64.asm",
    "src/PerfectHash/PerfectHashTableFastIndexEx_x64_01.asm",
    ":(exclude)src/PerfectHash/PerfectHashJit*.asm",
    *[f"src/PerfectHash/*.{ext}" for ext in (
        "c", "cpp", "h", "hpp", "cuh", "def", "mc", "man", "rc",
    )],
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    output = parser.parse_args().output
    if output.is_symlink() or (output.exists() and not (output / MARKER).is_file()):
        parser.error(f"Refusing to replace unmanaged directory {output}")

    # Use Git blobs, independent of local build products and autocrlf.
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True
    ).strip()
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", revision, "--", *SOURCES], cwd=ROOT
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "vendor"
        with zipfile.ZipFile(io.BytesIO(archive)) as files:
            files.extractall(staged)
        # The upstream implementation carries a redistribution restriction.
        # Use the crate's independent implementation of the same generator.
        (staged / RNG).write_bytes(subprocess.check_output(
            ["git", "show", f"{revision}:{PHILOX}"], cwd=ROOT
        ))
        cmake = staged / "src/PerfectHash/CMakeLists.txt"
        excluded = {f'"{name}"'.encode() for name in OMIT}
        cmake.write_bytes(b"".join(
            line for line in cmake.read_bytes().splitlines(keepends=True)
            if line.strip() not in excluded
        ))
        (staged / MARKER).write_text(revision + "\n", encoding="ascii")
        if output.exists():
            shutil.rmtree(output)
        staged.rename(output)
    print(f"Staged PerfectHash sources in {output}")


if __name__ == "__main__":
    main()
