# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Compare license files in release and conda archives with the checkout."""

import argparse
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
NOTICES = ("LICENSE", "THIRD-PARTY-NOTICES.md")


def check(archive, name, data):
    if data != (ROOT / name).read_bytes():
        raise SystemExit(f"{archive}: incorrect {name}")


def members(archive, names):
    # Native archives and sdists have a single top-level directory.
    pattern = "*.dist-info/licenses" if archive.suffix == ".whl" else "*"
    depth = len(PurePosixPath(pattern).parts) + 1
    entries = {}
    parents = set()
    for entry in names:
        path = PurePosixPath(entry.replace("\\", "/"))
        if path.name not in NOTICES or len(path.parts) != depth:
            continue
        if path.parent.match(pattern):
            if path.name in entries:
                raise SystemExit(f"{archive}: duplicate {path.name}")
            entries[path.name] = entry
            parents.add(path.parent)
    if len(parents) != 1 or entries.keys() != set(NOTICES):
        raise SystemExit(
            f"{archive}: expected both license files together in {pattern}"
        )
    return entries.items()


def verify(archive):
    if archive.name.endswith((".conda", ".tar.bz2")):
        # License files can land in either component of a .conda archive.
        from conda_package_handling.api import extract

        with tempfile.TemporaryDirectory() as directory:
            extract(str(archive.resolve()), dest_dir=directory)
            for name in NOTICES:
                notice = Path(directory) / "info/licenses" / name
                if not notice.is_file():
                    raise SystemExit(f"{archive}: missing info/licenses/{name}")
                check(archive, name, notice.read_bytes())
    elif archive.suffix in (".whl", ".zip"):
        with zipfile.ZipFile(archive) as package:
            for name, entry in members(archive, package.namelist()):
                check(archive, name, package.read(entry))
    elif archive.name.endswith(".tar.gz"):
        with tarfile.open(archive) as package:
            for name, entry in members(archive, package.getnames()):
                with package.extractfile(entry) as stream:
                    check(archive, name, stream.read())
    else:
        raise SystemExit(f"Unsupported release artifact: {archive}")
    print(f"Verified license files in {archive}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--conda", action="store_true", help="Only inspect packages in a conda channel"
    )
    args = parser.parse_args()
    checked = 0
    for path in args.directory.rglob("*"):
        if not path.is_file() or path.name == ".gitignore" or path.suffix == ".sha256":
            continue
        # conda-build also writes channel metadata. Match the upload globs.
        if args.conda and not path.name.endswith((".conda", ".tar.bz2")):
            continue
        verify(path)
        checked += 1
    if not checked:
        raise SystemExit(f"No package archives in {args.directory}")
