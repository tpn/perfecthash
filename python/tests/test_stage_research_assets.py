# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from perfecthash.docs.stage_research_assets import (
    RESEARCH_ARCHIVE_MANIFEST,
    restore_gh_pages_archive,
    split_gh_pages_archive,
)


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    docs = tmp_path / "archive"
    docs.mkdir()
    (docs / RESEARCH_ARCHIVE_MANIFEST).write_text(
        '{"schema": 1, "files": {}}', encoding="utf-8"
    )
    (docs / "index.html").write_bytes(b"original")
    return docs


@pytest.mark.parametrize("destination", [".", "nested", ".."])
def test_archive_rejects_overlapping_roots(archive: Path, destination: str) -> None:
    for operation in (restore_gh_pages_archive, split_gh_pages_archive):
        with pytest.raises(ValueError, match="overlap"):
            operation(archive, archive / destination)
    assert (archive / "index.html").read_bytes() == b"original"
    assert not (archive / "nested").exists()


@pytest.mark.parametrize("name", ["index.html", RESEARCH_ARCHIVE_MANIFEST])
def test_split_refuses_linked_output(archive: Path, tmp_path: Path, name: str) -> None:
    destination = tmp_path / "destination"
    destination.mkdir()
    notes = tmp_path / "notes"
    notes.write_bytes(b"keep")
    try:
        (destination / name).symlink_to(notes)
    except OSError as exc:
        pytest.skip(f"Cannot create file link: {exc}")
    with pytest.raises(ValueError, match="Unsafe archive destination"):
        split_gh_pages_archive(archive, destination)
    assert notes.read_bytes() == b"keep"


def test_restore_refuses_unrelated_directory(archive: Path, tmp_path: Path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / ".nojekyll").touch()
    notes = site / "notes"
    notes.write_bytes(b"keep")
    with pytest.raises(ValueError, match="Refusing"):
        restore_gh_pages_archive(archive, site)
    assert notes.read_bytes() == b"keep"


def test_restore_replaces_only_unmodified_output(archive: Path, tmp_path: Path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    restore_gh_pages_archive(archive, site)
    (archive / "index.html").write_bytes(b"updated")
    restore_gh_pages_archive(archive, site)
    assert (site / "index.html").read_bytes() == b"updated"

    # The local restore marker does not belong in a published archive.
    exported = split_gh_pages_archive(site, tmp_path / "export").parent
    assert {p.name for p in exported.iterdir()} == {
        "index.html",
        RESEARCH_ARCHIVE_MANIFEST,
    }

    (site / "index.html").write_bytes(b"local changes")
    with pytest.raises(ValueError, match="Refusing"):
        restore_gh_pages_archive(archive, site)
    assert (site / "index.html").read_bytes() == b"local changes"


def test_restore_preserves_site_on_invalid_archive(
    archive: Path, tmp_path: Path
) -> None:
    site = restore_gh_pages_archive(archive, tmp_path / "site")
    (archive / RESEARCH_ARCHIVE_MANIFEST).write_text(
        '{"schema": 1, "files": {"../escape": "bad"}}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unsafe"):
        restore_gh_pages_archive(archive, site)
    assert (site / "index.html").read_bytes() == b"original"


def test_restore_rejects_links(archive: Path, tmp_path: Path) -> None:
    site = restore_gh_pages_archive(archive, tmp_path / "site")
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(archive, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Cannot create directory link: {exc}")
    with pytest.raises(ValueError, match="overlap"):
        restore_gh_pages_archive(archive, alias)
    (site / "extra").symlink_to(archive, target_is_directory=True)
    with pytest.raises(ValueError, match="Unsafe"):
        restore_gh_pages_archive(archive, site)
    assert (archive / "index.html").read_bytes() == b"original"
