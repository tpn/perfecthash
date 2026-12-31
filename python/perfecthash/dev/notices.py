# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Compare license files in release and conda archives with the checkout."""

from __future__ import annotations

import argparse
import re
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import ItemsView, Iterable, Sequence
from importlib import import_module
from pathlib import Path, PurePosixPath

if __package__:
    from .._repo import resolve_repo_root
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from perfecthash._repo import resolve_repo_root

ROOT = resolve_repo_root()
NOTICES = ("LICENSE", "THIRD-PARTY-NOTICES.md")


# Approve runtime families covered by the wheel notices. Review additions
# explicitly, even when a repair tool adds a dependency transitively.
_WHEEL_LIBRARY = re.compile(
    r"(?:"
    r"(?:lib)?perfecthash(?:online(?:core)?|llvm|cuda|telemetry|hookagent|hookshim|icallpgo)?"
    r"|functionhook|libllvm|libxml2|libzstd|libz|libffi|liblzma|libc\+\+"
    r"|msvcp140(?:_[12]|_atomic_wait|_codecvt_ids)?|vcruntime140(?:_1)?|concrt140"
    r")"
    r"(?:[.-]\d+)*(?:-[0-9a-f]{8}|-[0-9a-f]{32})?"  # auditwheel / delvewheel
    r"(?:\.so(?:\.\d+)*|\.dylib|\.dll)",
    re.IGNORECASE,
)


def check_wheel_libraries(archive: Path, names: Iterable[str]) -> None:
    for entry in names:
        name = PurePosixPath(entry.replace("\\", "/")).name
        if re.search(
            r"\.(?:so(?:\.|$)|dylib$|dll$)", name, re.IGNORECASE
        ) and not _WHEEL_LIBRARY.fullmatch(name):
            raise SystemExit(f"{archive}: unexpected bundled library: {entry}")


def check(archive: Path, name: str, data: bytes) -> None:
    if data != (ROOT / name).read_bytes():
        raise SystemExit(f"{archive}: incorrect {name}")


def members(archive: Path, names: Iterable[str]) -> ItemsView[str, str]:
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


def verify(archive: Path) -> None:
    if archive.name.endswith((".conda", ".tar.bz2")):
        # License files can land in either component of a .conda archive.
        try:
            extract = import_module("conda_package_handling.api").extract
        except ModuleNotFoundError as exc:
            raise SystemExit(
                "Install conda-package-handling to verify conda packages."
            ) from exc

        with tempfile.TemporaryDirectory() as directory:
            extract(str(archive.resolve()), dest_dir=directory)
            for name in NOTICES:
                notice = Path(directory) / "info/licenses" / name
                if not notice.is_file():
                    raise SystemExit(f"{archive}: missing info/licenses/{name}")
                check(archive, name, notice.read_bytes())
    elif archive.suffix in (".whl", ".zip"):
        with zipfile.ZipFile(archive) as package:
            if archive.suffix == ".whl":
                check_wheel_libraries(archive, package.namelist())
            for name, entry in members(archive, package.namelist()):
                check(archive, name, package.read(entry))
    elif archive.name.endswith(".tar.gz"):
        with tarfile.open(archive) as tar:
            for name, entry in members(archive, tar.getnames()):
                stream = tar.extractfile(entry)
                if stream is None:
                    raise SystemExit(f"{archive}: invalid {entry}")
                with stream:
                    check(archive, name, stream.read())
    else:
        raise SystemExit(f"Unsupported release artifact: {archive}")
    print(f"Verified license files in {archive}")


def check_notices(dist_paths: Iterable[Path], *, conda: bool = False) -> None:
    for dist in dist_paths:
        checked = 0
        paths = sorted(dist.rglob("*")) if dist.is_dir() else [dist]
        for path in paths:
            if (
                not path.is_file()
                or path.name == ".gitignore"
                or path.suffix == ".sha256"
            ):
                continue
            # conda-build also writes channel metadata. Match the upload globs.
            if conda and not path.name.endswith((".conda", ".tar.bz2")):
                continue
            try:
                verify(path)
            except (zipfile.BadZipFile, tarfile.TarError) as exc:
                raise SystemExit(f"{path}: {exc}") from exc
            checked += 1
        if not checked:
            raise SystemExit(f"No package archives in {dist}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="+", type=Path)
    parser.add_argument(
        "--conda", action="store_true", help="Only inspect packages in a conda channel"
    )
    args = parser.parse_args(argv)
    check_notices(args.directory, conda=args.conda)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
