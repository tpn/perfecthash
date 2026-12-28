# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Generate and verify embedded *_RawCString.h template headers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .._repo import resolve_repo_root

RAW_CSTRING_DIR = "src/PerfectHash"
COMPILED_TABLE_DIR = "src/CompiledPerfectHashTable"

FIXED_TEMPLATES: tuple[tuple[str, str, bool], ...] = (
    ("src/CompiledPerfectHashTable/CMakeLists.txt", "CMakeLists_Text", False),
    (
        "include/PerfectHash/CompiledPerfectHash.props",
        "CompiledPerfectHash_VCProps",
        False,
    ),
    ("src/CompiledPerfectHashTable/Makefile", "Makefile_Makefile", False),
    ("include/PerfectHash/no_sal2.h", "no_sal2_CHeader", False),
    ("include/PerfectHash/CompiledPerfectHash.h", "CompiledPerfectHash_CHeader", True),
    (
        "include/PerfectHash/CompiledPerfectHashMacroGlue.h",
        "CompiledPerfectHashMacroGlue_CHeader",
        True,
    ),
)

COMPILED_SUFFIX_KINDS: dict[str, str] = {
    ".c": "CSource",
    ".h": "CHeader",
    ".cu": "CudaSource",
}


@dataclass(frozen=True)
class RawCStringPair:
    """Mapping between one template source file and its *_RawCString.h twin."""

    source_rel: str
    header_rel: str
    tag: str
    wrap: bool


def is_raw_cstring_related(rel_path: str) -> bool:
    """Return True if *rel_path* is a template input or *_RawCString.h output."""
    posix = Path(rel_path).as_posix()
    if posix.startswith(f"{COMPILED_TABLE_DIR}/"):
        return True
    if posix.startswith(f"{RAW_CSTRING_DIR}/") and posix.endswith("_RawCString.h"):
        return True
    return posix in {src for src, _, _ in FIXED_TEMPLATES}


def discover_pairs(
    root: Path | None = None, *, known_files: Iterable[str] | None = None
) -> list[RawCStringPair]:
    """Discover all (source template, *_RawCString.h) pairs in *root*."""
    repo = resolve_repo_root() if root is None else root
    compiled_dir = repo / COMPILED_TABLE_DIR
    raw_dir = repo / RAW_CSTRING_DIR
    if known_files is None and (not compiled_dir.is_dir() or not raw_dir.is_dir()):
        raise ValueError(f"Expected PerfectHash source tree at {repo}")

    raw_entries: list[tuple[str, str, bool]] = list(FIXED_TEMPLATES)
    fixed_sources = {src for src, _, _ in FIXED_TEMPLATES}

    if known_files is not None:
        known_set = {Path(item).as_posix() for item in known_files}
        compiled_rels = sorted(
            item
            for item in known_set
            if item.startswith(f"{COMPILED_TABLE_DIR}/")
            and "/" not in item.removeprefix(f"{COMPILED_TABLE_DIR}/")
        )
        existing_raw_headers = sorted(
            item
            for item in known_set
            if item.startswith(f"{RAW_CSTRING_DIR}/")
            and "/" not in item.removeprefix(f"{RAW_CSTRING_DIR}/")
            and item.endswith("_RawCString.h")
        )
    else:
        compiled_rels = [
            f"{COMPILED_TABLE_DIR}/{entry.name}"
            for entry in sorted(compiled_dir.iterdir())
            if entry.is_file()
        ]
        existing_raw_headers = [
            f"{RAW_CSTRING_DIR}/{existing.name}"
            for existing in sorted(raw_dir.glob("*_RawCString.h"))
        ]

    for rel in compiled_rels:
        if rel in fixed_sources:
            continue
        entry_path = Path(rel)
        kind = COMPILED_SUFFIX_KINDS.get(entry_path.suffix)
        if kind is None:
            raise ValueError(
                f"Unsupported compiled-table template suffix in {rel}: "
                f"{entry_path.suffix}"
            )
        raw_entries.append((rel, f"{entry_path.stem}_{kind}", True))

    pairs = [
        RawCStringPair(
            source_rel=source_rel,
            header_rel=f"{RAW_CSTRING_DIR}/{tag}_RawCString.h",
            tag=tag,
            wrap=wrap,
        )
        for source_rel, tag, wrap in sorted(raw_entries, key=lambda item: item[1])
    ]

    expected_headers = {pair.header_rel for pair in pairs}
    for rel_existing in existing_raw_headers:
        if rel_existing not in expected_headers:
            raise ValueError(
                f"Orphaned RawCString header without source template: {rel_existing}"
            )

    return pairs


def render_raw_cstring(
    source_text: str, *, source_name: str, tag: str, wrap: bool
) -> str:
    """Render *source_text* into its deterministic ``*_RawCString.h`` C header."""
    stem, kind = tag.rsplit("_", 1)
    symbol = f"{stem}{kind}"
    normalized = source_text.replace("\r\n", "\n").replace("\r", "\n")
    source_lines = normalized.split("\n")
    if source_lines and source_lines[-1] == "":
        source_lines = source_lines[:-1]

    body_lines: list[str] = []
    if wrap:
        body_lines.extend(["", "//", f"// Begin {source_name}.", "//", ""])
    body_lines.extend(source_lines)
    if wrap:
        body_lines.extend(["", "//", f"// End {source_name}.", "//", ""])

    escaped_lines = [
        '    "'
        + line.replace("\\", "\\\\").replace('"', '\\"').replace("\t", "\\t")
        + '\\n"'
        for line in body_lines
    ]

    return "\n".join(
        [
            "//",
            "// Auto-generated.",
            "//",
            "",
            "DECLSPEC_ALIGN(16)",
            f"const CHAR {symbol}RawCStr[] =",
            *escaped_lines,
            ";",
            "",
            f"const STRING {symbol}RawCString = {{",
            f"    sizeof({symbol}RawCStr) - sizeof(CHAR),",
            f"    sizeof({symbol}RawCStr),",
            "#ifdef _WIN64",
            "    0,",
            "#endif",
            f"    (PCHAR)&{symbol}RawCStr,",
            "};",
            "",
            "#ifndef RawCString",
            f"#define RawCString (&{symbol}RawCString)",
            "#endif",
            "",
        ]
    )


def check_raw_cstring_texts(
    root: Path,
    read_text: Callable[[str], str | None],
    *,
    known_files: Iterable[str] | None = None,
) -> tuple[int, list[str]]:
    """Compare all RawCString pairs using a custom text reader (e.g. staged index)."""
    pairs = discover_pairs(root, known_files=known_files)
    drifted: list[str] = []
    for pair in pairs:
        src_text = read_text(pair.source_rel)
        if src_text is None:
            raise ValueError(f"Missing RawCString template source: {pair.source_rel}")
        expected = render_raw_cstring(
            src_text,
            source_name=Path(pair.source_rel).name,
            tag=pair.tag,
            wrap=pair.wrap,
        )
        cur_text = read_text(pair.header_rel)
        if cur_text is None:
            drifted.append(pair.header_rel)
            continue
        actual = cur_text.replace("\r\n", "\n").replace("\r", "\n")
        if actual != expected:
            drifted.append(pair.header_rel)
    return len(pairs), drifted


def sync_raw_cstrings(
    root: Path | None = None, *, check: bool = False
) -> tuple[int, list[Path]]:
    """Verify or regenerate all ``src/PerfectHash/*_RawCString.h`` headers."""
    repo = resolve_repo_root() if root is None else root
    pairs = discover_pairs(repo)
    changed: list[Path] = []
    for pair in pairs:
        src_path = repo / pair.source_rel
        out_path = repo / pair.header_rel
        if not src_path.is_file():
            raise ValueError(f"Missing RawCString template source: {src_path}")
        expected = render_raw_cstring(
            src_path.read_text(encoding="utf-8"),
            source_name=src_path.name,
            tag=pair.tag,
            wrap=pair.wrap,
        )
        current = (
            out_path.read_text(encoding="utf-8")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            if out_path.is_file()
            else None
        )
        if current != expected:
            changed.append(out_path)
            if not check:
                out_path.write_bytes(expected.encode("utf-8"))
    return len(pairs), changed
