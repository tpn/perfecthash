# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Validate the staging request before either release driver removes anything."""

import sys
from pathlib import Path


def staging_path(request: str, package: str, *outputs: str) -> Path:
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

    root = Path(__file__).resolve().parent.parent
    # A link within a directory about to be cleaned must survive too.
    paths = {requested.absolute(), requested.resolve(), stage}
    destinations = {
        p for out in map(Path, outputs) for p in (out.absolute(), out.resolve())
    }
    for path in paths:
        for protected in (root, Path.home().resolve(), Path.cwd().resolve()):
            if path == path.parent or path == protected or path in protected.parents:
                sys.exit(f"unsafe staging directory: {path}")
        for other in destinations:
            if path == other or path in other.parents or other in path.parents:
                sys.exit(f"overlapping staging and output directories: {path}, {other}")
    return stage


if __name__ == "__main__":
    print(staging_path(*sys.argv[1:]))
