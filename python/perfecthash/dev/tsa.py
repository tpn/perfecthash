# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Align trailing continuation backslashes in multiline #define directives."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

SOURCE_SUFFIXES = {".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".inc"}
PRUNED_DIR_NAMES = frozenset(
    {
        ".computelab",
        ".git",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".roborev",
        ".ruff_cache",
        ".svn",
        ".tox",
        ".venv",
        ".worktrees",
        "CMakeFiles",
        "__pycache__",
        "_site",
        "node_modules",
        "target",
    }
)
VENDORED_REL_PREFIXES = ("examples/sqlite-online-jit/sqlite/",)
_DEFINE_RE = re.compile(
    r"^(?:\ufeff)?[ \t]*#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)"
)


def is_vendored_source(path: Path | str) -> bool:
    """Return True when *path* lies inside a vendored third-party snapshot."""
    posix = Path(path).as_posix()
    return any(
        posix.startswith(prefix) or f"/{prefix}" in posix
        for prefix in VENDORED_REL_PREFIXES
    )


def _split_line_ending(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith(("\n", "\r")):
        return line[:-1], line[-1:]
    return line, ""


def _ends_with_backslash(line: str) -> bool:
    content, _ = _split_line_ending(line)
    return content.endswith("\\")


def _align_macro_lines(raw_lines: list[str], width: int | None) -> list[str]:
    if len(raw_lines) < 2:
        return raw_lines

    lines: list[str] = []
    endings: list[str] = []
    for raw_line in raw_lines:
        line, ending = _split_line_ending(raw_line)
        lines.append(line)
        endings.append(ending)

    content_lines: list[str] = []
    last_idx = len(lines) - 1
    for index, line in enumerate(lines):
        content = line.rstrip(" \t")
        if index != last_idx and content.endswith("\\"):
            content = content[:-1].rstrip(" \t")
        content_lines.append(content)

    longest_length = max(len(line) for line in content_lines)
    column = longest_length + 1
    if width is not None:
        column = max(width - 1, column)

    aligned: list[str] = [
        f"{line.ljust(column)}\\{endings[index]}"
        for index, line in enumerate(content_lines[:-1])
    ]
    aligned.append(raw_lines[-1])
    return aligned


def align_trailing_slashes(text: str, width: int | None = None) -> str:
    """Align backslash continuations in multiline ``#define`` directives.

    By default (``width=None``), each macro's trailing backslashes align one
    column past the longest line of that macro (including its final line),
    leaving non-macro lines and string literals untouched. Passing ``width``
    enforces a minimum 1-based backslash column.
    """
    if width is not None and width < 2:
        raise ValueError("width must be at least 2")

    lines = text.splitlines(True)
    lineno = 0
    total = len(lines)
    while lineno < total:
        content, _ = _split_line_ending(lines[lineno])
        if not (_DEFINE_RE.match(content) and content.endswith("\\")):
            lineno += 1
            continue

        first_lineno = lineno
        last_lineno = lineno + 1
        while last_lineno < total and _ends_with_backslash(lines[last_lineno]):
            last_lineno += 1

        # Ignore an unterminated continuation at EOF so its trailing slash is kept.
        if last_lineno == total:
            break

        old_block = lines[first_lineno : last_lineno + 1]
        new_block = _align_macro_lines(old_block, width)
        if new_block != old_block:
            lines[first_lineno : last_lineno + 1] = new_block
        lineno = last_lineno + 1

    return "".join(lines)


def _should_prune_dir(entry: Path, walk_root: Path) -> bool:
    name = entry.name
    if name in PRUNED_DIR_NAMES:
        return True
    if (name == "build" or name.startswith("build-")) and (
        (entry / "CMakeCache.txt").exists()
        or (entry / "build.ninja").exists()
        or (walk_root / "CMakePresets.json").exists()
    ):
        return True
    return (
        name == "sqlite"
        and entry.parent.name == "sqlite-online-jit"
        and (entry / "sqlite3.c").is_file()
    )


def _walk_dir(directory: Path, walk_root: Path) -> Iterator[Path]:
    for entry in sorted(directory.iterdir()):
        if entry.is_symlink():
            continue
        if entry.is_dir():
            if not _should_prune_dir(entry, walk_root):
                yield from _walk_dir(entry, walk_root)
        elif (
            entry.suffix.lower() in SOURCE_SUFFIXES
            and entry.is_file()
            and not is_vendored_source(entry)
        ):
            yield entry


def _sources(paths: Iterable[Path]) -> Iterator[Path]:
    for path in paths:
        if path.is_dir():
            yield from _walk_dir(path, path)
        elif path.suffix.lower() in SOURCE_SUFFIXES:
            yield path
        else:
            raise ValueError(f"Unsupported source file: {path}")


def align_files(
    paths: Iterable[Path], *, width: int | None = None, check: bool = False
) -> tuple[int, list[Path]]:
    files = dict.fromkeys(_sources(paths))
    changed: list[Path] = []
    for path in files:
        original = path.read_bytes()
        # Round-trip non-UTF-8 bytes and preserve any initial UTF-8 BOM.
        text = original.decode("utf-8-sig", errors="surrogateescape")
        aligned = align_trailing_slashes(text, width=width)
        if aligned != text:
            changed.append(path)
            if not check:
                encoding = (
                    "utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8"
                )
                path.write_bytes(aligned.encode(encoding, errors="surrogateescape"))
    return len(files), changed
