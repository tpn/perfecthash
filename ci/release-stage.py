# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Validate the staging request before either release driver removes anything."""

import sys
from pathlib import Path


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
            if path == path.parent or path == protected or path in protected.parents:
                sys.exit(f"unsafe staging directory: {path}")
        for _, other in destinations:
            if path == other or path in other.parents or other in path.parents:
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
            if any(t == other or t in other.parents for t in (target, resolved)):
                sys.exit(f"cleanup would remove the {name} directory: {target}")
    return stage


if __name__ == "__main__":
    print(staging_path(*sys.argv[1:]))
