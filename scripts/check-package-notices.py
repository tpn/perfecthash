# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Compare license files in release and conda archives with the checkout."""

import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
NOTICES = ("LICENSE", "THIRD-PARTY-NOTICES.md")


def check(archive, name, data):
    if data != (ROOT / name).read_bytes():
        raise SystemExit(f"{archive}: incorrect {name}")


def member(archive, names, name):
    # Native archives and sdists have a single top-level directory.
    pattern = "*.dist-info/licenses" if archive.suffix == ".whl" else "*"
    depth = len(PurePosixPath(pattern).parts) + 1
    matches = []
    for entry in names:
        path = PurePosixPath(entry.replace("\\", "/"))
        if len(path.parts) == depth and path.match(f"{pattern}/{name}"):
            matches.append(entry)
    if len(matches) != 1:
        raise SystemExit(f"{archive}: expected one {pattern}/{name}, got {matches}")
    return matches[0]


def verify(archive):
    if archive.name.endswith((".conda", ".tar.bz2")):
        # License files can land in either component of a .conda archive.
        from conda_package_handling.api import extract

        with tempfile.TemporaryDirectory() as directory:
            extract(str(archive.resolve()), dest_dir=directory)
            for name in NOTICES:
                check(
                    archive,
                    name,
                    (Path(directory) / "info/licenses" / name).read_bytes(),
                )
    elif archive.suffix in (".whl", ".zip"):
        with zipfile.ZipFile(archive) as package:
            for name in NOTICES:
                check(
                    archive,
                    name,
                    package.read(member(archive, package.namelist(), name)),
                )
    elif archive.name.endswith(".tar.gz"):
        with tarfile.open(archive) as package:
            for name in NOTICES:
                entry = member(archive, package.getnames(), name)
                with package.extractfile(entry) as stream:
                    check(archive, name, stream.read())
    else:
        return False
    print(f"Verified license files in {archive}")
    return True


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: check-package-notices.py ARCHIVE_DIRECTORY")
    directory = Path(sys.argv[1])
    checked = 0
    for path in directory.rglob("*"):
        if path.is_file() and verify(path):
            checked += 1
    if not checked:
        raise SystemExit(f"No package archives in {directory}")
