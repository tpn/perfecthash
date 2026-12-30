# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Validate the staging request before either release driver removes anything."""

import os
import sys
from pathlib import Path


def contains(directory: Path, path: Path) -> bool:
    if directory == path or directory in path.parents:
        return True
    # Case-insensitive volumes can give an existing directory two spellings.
    return directory.exists() and any(
        parent.exists() and directory.samefile(parent)
        for parent in (path, *path.parents)
    )


def staging_path(
    request: str, package: str, build: str, install: str, dist: str, *cleanup: str
) -> Path:
    if not request.strip():
        sys.exit("empty staging directory")
    if Path(package).name != package:
        sys.exit(f"invalid package name: {package}")
    requested = Path(request)
    # Accept either a staging root or the exact package directory. Only the
    # latter may be replaced, and the archive must always have this root name.
    leaf = requested if requested.name == package else requested / package
    stage = leaf.parent.resolve() / package
    if leaf.is_symlink() or leaf.resolve() != stage:
        sys.exit(f"refusing redirected package directory: {leaf}")

    checkout = Path(__file__).absolute().parent.parent
    root = checkout.resolve()
    # Check both the link itself and its destination against cleanup targets.
    outputs = {"build": Path(build), "install": Path(install), "dist": Path(dist)}
    destinations = [
        (name, path)
        for name, out in outputs.items()
        for path in {out.absolute(), out.resolve()}
    ]
    for path in (requested.absolute(), requested.resolve(), stage):
        for protected in (root, Path.home().resolve(), Path.cwd().resolve()):
            if path == path.parent or contains(path, protected):
                sys.exit(f"unsafe staging directory: {path}")
        for _, other in destinations:
            if contains(path, other) or contains(other, path):
                sys.exit(f"overlapping staging and output directories: {path}, {other}")

    # A redirected base can make otherwise disjoint defaults belong to a
    # different project. A custom or skipped output can also live inside one.
    for target in map(Path, cleanup):
        resolved = target.resolve()
        if resolved != root / target.relative_to(checkout):
            sys.exit(f"refusing redirected cleanup directory: {target}")
        for name, other in destinations:
            if name == target.name.lower():
                continue
            if any(contains(t, other) for t in (target, resolved)):
                sys.exit(f"cleanup would remove the {name} directory: {target}")
    return stage


if __name__ == "__main__":
    # Return exactly the validated filesystem path, even with a lossy
    # PYTHONIOENCODING. The release driver uses this value for deletion.
    sys.stdout.buffer.write(os.fsencode(staging_path(*sys.argv[1:])) + b"\n")
