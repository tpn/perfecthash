#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: BSD-3-Clause

"""Stage the native sources from Git HEAD for a self-contained sys crate."""

import argparse
import io
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "rust/perfecthash-sys/vendor"
MARKER = ".perfecthash-source"

# Skip CLI templates and the Unix implementations replaced by the crate.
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
    *[f":(exclude)src/PerfectHash/{name}" for name in sorted(OMIT)],
    "LICENSE",
    "CMakeLists.txt",
    "cmake/*.cmake",
    "cmake/*.cmake.in",
    "include/PerfectHash",
    "src/CMakeLists.txt",
    "src/PhDict",
    "src/PhString",
    "src/PerfectHashVersion.rc",
    "src/PerfectHashAsm/CMakeLists.txt",
    "src/PerfectHash/CMakeLists.txt",
    "src/PerfectHash/*_x64.asm",
    "src/PerfectHash/PerfectHashTableFastIndexEx_x64_01.asm",
    ":(exclude)src/PerfectHash/PerfectHashJit*.asm",
    *[
        f"src/PerfectHash/*.{ext}"
        for ext in (
            "c",
            "cpp",
            "h",
            "hpp",
            "cuh",
            "def",
            "mc",
            "man",
            "rc",
        )
    ],
]


def check_package_inputs(parser):
    # Include the staging helper, Cargo manifests and both crate trees.
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", "rust"],
        cwd=ROOT,
    ):
        parser.error("Commit the Rust workspace changes before packaging")

    # Cargo's explicit sys include list can also pick up ignored files.
    # Ask Cargo which ones it would ship, leaving ordinary scratch files alone.
    crate = DEFAULT.parent
    ignored = subprocess.check_output(
        [
            "git",
            "ls-files",
            "--others",
            "--ignored",
            "--exclude-standard",
            "-z",
            "--",
            ".",
            ":(exclude)vendor",
        ],
        cwd=crate,
    ).split(b"\0")
    if any(ignored):
        files = subprocess.check_output(
            ["cargo", "package", "--list", "--allow-dirty"], cwd=crate
        ).splitlines()
        # Git uses forward slashes even on Windows.
        if os.name == "nt":
            files = [name.replace(b"\\", b"/") for name in files]
        if set(ignored).intersection(files):
            parser.error("Commit the Rust workspace changes before packaging")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument(
        "--package",
        action="store_true",
        help="Stage and verify both Cargo archives in one step",
    )
    args = parser.parse_args()
    output = args.output
    if args.package:
        if output != DEFAULT:
            parser.error("--package requires the default vendor directory")
        check_package_inputs(parser)
    if output.is_symlink() or (output.exists() and not (output / MARKER).is_file()):
        parser.error(f"Refusing to replace unmanaged directory {output}")

    # Use Git blobs, independent of local build products and autocrlf.
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True
    ).strip()
    archive = subprocess.check_output(
        [
            "git",
            "-c",
            "core.autocrlf=false",
            "-c",
            "core.eol=lf",
            "archive",
            "--format=zip",
            revision,
            "--",
            *SOURCES,
        ],
        cwd=ROOT,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "vendor"
        with zipfile.ZipFile(io.BytesIO(archive)) as files:
            files.extractall(staged)
        cmake = staged / "src/PerfectHash/CMakeLists.txt"
        excluded = {f'"{name}"'.encode() for name in OMIT}
        cmake.write_bytes(
            b"".join(
                line
                for line in cmake.read_bytes().splitlines(keepends=True)
                if line.strip() not in excluded
            )
        )
        (staged / MARKER).write_bytes((revision + "\n").encode("ascii"))
        if output.exists():
            shutil.rmtree(output)
        staged.rename(output)
    print(f"Staged PerfectHash sources in {output}", flush=True)
    if args.package:
        # Cargo counts the explicitly included, ignored vendor files as dirty.
        subprocess.run(
            ["cargo", "package", "--workspace", "--allow-dirty"],
            cwd=ROOT / "rust",
            check=True,
        )


if __name__ == "__main__":
    main()
