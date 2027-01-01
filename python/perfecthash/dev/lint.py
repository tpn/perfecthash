# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Fast repository linters, pre-commit checks and local Git hook installer."""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence, Set
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from .._repo import _is_repo_root, resolve_repo_root
from . import cnf, raw_cstrings, tsa

LintMode = Literal["full", "staged", "paths"]

MANAGED_HOOK_MARKER = "# perfecthash-managed-pre-commit"
GENERATED_ETW_HEADER = "include/PerfectHash/PerfectHashEvents.h"
FILEWORK_HEADER = "src/PerfectHash/PerfectHashFileWork.h"

CONDA_RECIPE_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "conda/recipe/build.sh",
        "conda/staged-recipes/recipes/perfecthash/build.sh",
    ),
    (
        "conda/recipe/build-python.sh",
        "conda/staged-recipes/recipes/perfecthash/build-python.sh",
    ),
)

MANAGED_PYTHON_EXACT = frozenset(
    {
        "hatch_build.py",
        "pyproject.toml",
        "rust/scripts/stage-vendor.py",
    }
)
MANAGED_PYTHON_PREFIXES = ("python/", "scripts/")

BINARY_SUFFIXES = frozenset(
    {
        ".a",
        ".bin",
        ".bz2",
        ".conda",
        ".dbg",
        ".dll",
        ".dylib",
        ".exe",
        ".gz",
        ".ico",
        ".jpg",
        ".jpeg",
        ".keys",
        ".lib",
        ".obj",
        ".o",
        ".otf",
        ".pdf",
        ".pht1",
        ".phwasm",
        ".png",
        ".pyc",
        ".so",
        ".tar",
        ".ttf",
        ".wasm",
        ".webp",
        ".whl",
        ".woff",
        ".woff2",
        ".xz",
        ".zip",
    }
)

LEGACY_REF_EXCLUDES = frozenset(
    {
        ".github/workflows/windows.yml",
        "python/perfecthash/dev/lint.py",
        "python/tests/test_dev_cli.py",
    }
)

_CONFLICT_MARKER_RE = re.compile(rb"^(?:<{7}(?: .*)?|>{7}(?: .*)?)\r?$", re.M)
_BSD_SPDX_RE = re.compile(
    rb'^[ \t]*"?(?:(?:[#;*]|//|/\*|--|<!--|rem)[^\r\n]*)?'
    rb"SPDX-License-Identifier:[^\r\n]*\bBSD-3-Clause\b",
    re.M | re.I,
)
_LEGACY_REF_RE = re.compile(
    r"wdk[\\/]+10[\\/]+|"
    r"(?:ks|kx|mac)amd64\.inc|"
    r"bin[\\/]+(?:timemem|iaca|pdbex)\.exe|"
    r"deviceQuery\.exe|"
    r"timemem(?:\.exe)?[ \t]+(?:\.[\\/]+)?PerfectHash",
    re.I,
)
_MACRO_BLOCK_RE = re.compile(
    r"^#[ \t]*define[ \t]+(VERB_(?:CONTEXT_|VCPROJECT_|SUBMAKEFILE_)?FILE_WORK_TABLE)"
    r"\b[^\n]*\\\n((?:[^\n]*\\\n)*[^\n]*)",
    re.M,
)
_ENTRY_CALL_RE = re.compile(
    r"\b(?:FIRST_ENTRY|ENTRY|LAST_ENTRY)\s*\(([^()]*?(?:\([^()]*\)[^()]*)*)\)",
    re.S,
)


@dataclass
class CheckResult:
    """Outcome of one named lint or consistency check."""

    name: str
    ok: bool
    summary: str
    details: list[str] = field(default_factory=list)


@dataclass
class LintReport:
    """Aggregated outcome of a ``ph dev lint`` or ``ph dev pre-commit`` run."""

    ok: bool
    mode: LintMode
    fixed: bool
    checks: list[CheckResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "fixed": self.fixed,
            "checks": [asdict(item) for item in self.checks],
        }


def _venv_bin_dirs() -> list[Path]:
    bin_name = "Scripts" if os.name == "nt" else "bin"
    candidates = [
        Path(sys.executable).parent,
        Path(sys.prefix) / bin_name,
        Path(sys.executable).resolve().parent,
    ]
    unique: list[Path] = []
    for candidate in candidates:
        if candidate.is_dir() and candidate not in unique:
            unique.append(candidate)
    return unique


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    current_path = env.get("PATH", "")
    path_parts = current_path.split(os.pathsep) if current_path else []
    prepend = [str(d) for d in _venv_bin_dirs() if str(d) not in path_parts]
    if prepend:
        env["PATH"] = os.pathsep.join([*prepend, *path_parts])
    return env


def _tool_cmd(tool: str, module: str | None = None) -> list[str] | None:
    exe_name = f"{tool}.exe" if os.name == "nt" else tool
    for bin_dir in _venv_bin_dirs():
        sibling = bin_dir / exe_name
        if sibling.is_file():
            return [str(sibling)]
    found = shutil.which(tool)
    if found:
        return [found]
    mod = module or tool
    probe = subprocess.run(
        [sys.executable, "-c", f"import {mod}"],
        capture_output=True,
        check=False,
        env=_clean_env(),
    )
    if probe.returncode == 0:
        return [sys.executable, "-m", mod]
    return None


def _git_tracked_files(root: Path) -> list[str]:
    try:
        tracked = subprocess.check_output(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
            ],
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        candidates = [path.relative_to(root).as_posix() for path in root.rglob("*")]
    else:
        candidates = tracked.decode("utf-8", errors="surrogateescape").split("\0")
    return sorted(
        item
        for item in candidates
        if item and not cnf.pruned(item) and (root / item).is_file()
    )


def _git_index_files(root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--cached", "-z"],
        capture_output=True,
        check=True,
    )
    return sorted(
        item
        for item in proc.stdout.decode("utf-8", errors="surrogateescape").split("\0")
        if item
    )


def _git_staged_files(root: Path, *, added_only: bool = False) -> list[str]:
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "diff",
            "--cached",
            "--name-only",
            "--diff-filter=A" if added_only else "--diff-filter=ACMR",
            *(["--no-renames"] if added_only else []),
            "-z",
        ],
        capture_output=True,
        check=True,
    )
    return sorted(
        item
        for item in proc.stdout.decode("utf-8", errors="surrogateescape").split("\0")
        if item
    )


def _git_partially_staged(root: Path, rel_paths: Sequence[str]) -> set[str]:
    if not rel_paths:
        return set()
    proc = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", "-z", "--", *rel_paths],
        capture_output=True,
        check=True,
    )
    return {
        item
        for item in proc.stdout.decode("utf-8", errors="surrogateescape").split("\0")
        if item
    }


def _read_staged_bytes(root: Path, rel_path: str) -> bytes | None:
    proc = subprocess.run(
        ["git", "-C", str(root), "show", f":{rel_path}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _is_managed_python(rel_path: str) -> bool:
    return rel_path in MANAGED_PYTHON_EXACT or rel_path.startswith(
        MANAGED_PYTHON_PREFIXES
    )


def _is_managed_js(rel_path: str) -> bool:
    if rel_path.startswith("wasm/") and rel_path.endswith(".mjs"):
        return True
    if (
        rel_path.startswith("docs/guide/assets/")
        and rel_path.endswith(".js")
        and not rel_path.startswith("docs/guide/assets/pdf-viewer")
    ):
        return True
    return rel_path.startswith("python/perfecthash/ui/assets/") and rel_path.endswith(
        ".js"
    )


def check_filework_order(text: str) -> list[str]:
    """Verify VERB_FILE_WORK_TABLE stream and contiguity invariants."""
    cleaned = "\n".join(
        line
        for line in text.replace("\r\n", "\n").splitlines()
        if not line.lstrip().startswith("//")
    )
    tables: dict[str, list[list[str]]] = {}
    for match in _MACRO_BLOCK_RE.finditer(cleaned):
        table_name = match.group(1)
        body = match.group(2)
        rows: list[list[str]] = []
        for call in _ENTRY_CALL_RE.finditer(body):
            raw_args = call.group(1).replace("\\", "")
            args = [part.strip() for part in raw_args.split(",") if part.strip()]
            rows.append(args)
        tables[table_name] = rows

    errors: list[str] = []
    main_rows = tables.get("VERB_FILE_WORK_TABLE")
    if not main_rows:
        return [f"Could not parse VERB_FILE_WORK_TABLE in {FILEWORK_HEADER}"]

    main_names: list[str] = []
    owner_sig: tuple[str, str, str] | None = None
    owner_name: str | None = None
    for index, row in enumerate(main_rows):
        if len(row) != 10:
            errors.append(
                f"VERB_FILE_WORK_TABLE entry #{index + 1} has {len(row)} columns "
                "(expected 10)"
            )
            continue
        name = row[2]
        suffix, extension, stream, base = row[6], row[7], row[8], row[9]
        sig = (suffix, extension, base)
        main_names.append(name)
        if stream == "NO_STREAM_NAME":
            owner_sig = sig
            owner_name = name
        else:
            if index == 0 or owner_sig is None:
                errors.append(
                    f"Stream entry {name} must immediately follow its owning file entry"
                )
            elif sig != owner_sig:
                errors.append(
                    f"Stream entry {name} {sig} does not match preceding file "
                    f"{owner_name} {owner_sig}"
                )

    for sub_table in (
        "VERB_CONTEXT_FILE_WORK_TABLE",
        "VERB_VCPROJECT_FILE_WORK_TABLE",
        "VERB_SUBMAKEFILE_FILE_WORK_TABLE",
    ):
        sub_rows = tables.get(sub_table)
        if not sub_rows:
            errors.append(f"Could not parse {sub_table} in {FILEWORK_HEADER}")
            continue
        sub_names = [row[2] for row in sub_rows if len(row) >= 3]
        if not sub_names or sub_names[0] not in main_names:
            errors.append(
                f"{sub_table} first entry {sub_names[:1]} missing from "
                "VERB_FILE_WORK_TABLE"
            )
            continue
        start = main_names.index(sub_names[0])
        actual_slice = main_names[start : start + len(sub_names)]
        if actual_slice != sub_names:
            errors.append(
                f"{sub_table} entries {sub_names} are not contiguous in "
                f"VERB_FILE_WORK_TABLE (found {actual_slice})"
            )

    return errors


def _check_hygiene(
    root: Path,
    rel_paths: Sequence[str],
    read_bytes: Callable[[str], bytes | None],
    *,
    full_tree: bool,
) -> CheckResult:
    issues: list[str] = []

    if GENERATED_ETW_HEADER in rel_paths or (
        full_tree and (root / GENERATED_ETW_HEADER).exists()
    ):
        issues.append(
            f"{GENERATED_ETW_HEADER}: generated ETW header must remain in the "
            "build directory"
        )

    forbidden_re: re.Pattern[str] | None = None
    if any(p.startswith("docs/guide/") and p.endswith(".qmd") for p in rel_paths):
        from ..docs.build_research_catalog import FORBIDDEN_PUBLIC_TERMS

        forbidden_re = FORBIDDEN_PUBLIC_TERMS

    yaml_mod: Any = None
    if any(p.endswith((".yml", ".yaml", ".cff")) for p in rel_paths):
        try:
            yaml_mod = importlib.import_module("yaml")
        except ModuleNotFoundError:
            yaml_mod = None

    for rel in rel_paths:
        suffix = Path(rel).suffix.lower()
        if suffix in BINARY_SUFFIXES or tsa.is_vendored_source(rel):
            continue
        raw = read_bytes(rel)
        if raw is None or b"\x00" in raw:
            continue

        # Vendored snapshots are skipped above. No other imported file
        # declares this SPDX identifier.
        bsd = _BSD_SPDX_RE.search(raw)
        if bsd:
            line_no = raw[: bsd.start()].count(b"\n") + 1
            issues.append(
                f"{rel}:{line_no}: BSD-3-Clause SPDX header in first-party code, "
                "expected Apache-2.0"
            )

        conflict = _CONFLICT_MARKER_RE.search(raw)
        if conflict:
            line_no = raw[: conflict.start()].count(b"\n") + 1
            issues.append(f"{rel}:{line_no}: unresolved Git merge-conflict marker")

        text = raw.decode("utf-8", errors="replace")
        if rel not in LEGACY_REF_EXCLUDES:
            legacy = _LEGACY_REF_RE.search(text)
            if legacy:
                line_no = text[: legacy.start()].count("\n") + 1
                issues.append(
                    f"{rel}:{line_no}: reference to removed legacy header/tool "
                    f"{legacy.group(0)!r}"
                )

        if (
            forbidden_re is not None
            and rel.startswith("docs/guide/")
            and rel.endswith(".qmd")
        ):
            bad = forbidden_re.search(text)
            if bad:
                line_no = text[: bad.start()].count("\n") + 1
                issues.append(
                    f"{rel}:{line_no}: forbidden confidential term {bad.group(0)!r}"
                )

        if suffix == ".json":
            try:
                json.loads(raw.decode("utf-8-sig"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                issues.append(f"{rel}: invalid JSON ({exc})")
        elif (
            yaml_mod is not None
            and suffix in {".yml", ".yaml", ".cff"}
            and "{{" not in text
            and "{%" not in text
        ):
            try:
                yaml_mod.safe_load(raw.decode("utf-8-sig"))
            except Exception as exc:
                issues.append(f"{rel}: invalid YAML ({exc})")

    check_conda = full_tree or any(p.startswith("conda/") for p in rel_paths)
    if check_conda:
        for primary, staged in CONDA_RECIPE_PAIRS:
            left = read_bytes(primary)
            right = read_bytes(staged)
            if left is not None and right is not None and left != right:
                issues.append(f"Conda recipe drift: {primary} != {staged}")

    return CheckResult(
        name="hygiene",
        ok=not issues,
        summary=(
            f"checked {len(rel_paths)} files"
            if not issues
            else f"{len(issues)} hygiene issue(s)"
        ),
        details=issues,
    )


def _check_filework(
    rel_paths: Sequence[str],
    read_bytes: Callable[[str], bytes | None],
    *,
    full_tree: bool,
) -> CheckResult | None:
    if not full_tree and FILEWORK_HEADER not in rel_paths:
        return None
    raw = read_bytes(FILEWORK_HEADER)
    if raw is None:
        return None
    errors = check_filework_order(raw.decode("utf-8", errors="replace"))
    return CheckResult(
        name="filework-order",
        ok=not errors,
        summary=(
            "VERB_FILE_WORK_TABLE ordering verified"
            if not errors
            else f"{len(errors)} ordering violation(s) in {FILEWORK_HEADER}"
        ),
        details=errors,
    )


def _check_tsa(
    root: Path,
    rel_paths: Sequence[str],
    read_bytes: Callable[[str], bytes | None],
    *,
    mode: LintMode,
    fix: bool,
) -> CheckResult | None:
    candidates = [
        rel
        for rel in rel_paths
        if Path(rel).suffix.lower() in tsa.SOURCE_SUFFIXES
        and not tsa.is_vendored_source(rel)
    ]
    if not candidates:
        return None

    if mode != "staged":
        _, changed_paths = tsa.align_files(
            [root / rel for rel in candidates], check=not fix
        )
        changed = [p.relative_to(root).as_posix() for p in changed_paths]
        if fix:
            summary = (
                f"aligned {len(changed)} of {len(candidates)} file(s)"
                if changed
                else f"checked {len(candidates)} file(s)"
            )
            return CheckResult(name="tsa", ok=True, summary=summary, details=changed)
        return CheckResult(
            name="tsa",
            ok=not changed,
            summary=(
                f"checked {len(candidates)} file(s)"
                if not changed
                else f"{len(changed)} file(s) need `uv run ph dev tsa` alignment"
            ),
            details=changed,
        )

    drifted: list[str] = []
    for rel in candidates:
        raw = read_bytes(rel)
        if raw is None:
            continue
        text = raw.decode("utf-8-sig", errors="surrogateescape")
        if tsa.align_trailing_slashes(text) != text:
            drifted.append(rel)
    return CheckResult(
        name="tsa",
        ok=not drifted,
        summary=(
            f"checked {len(candidates)} staged file(s)"
            if not drifted
            else f"{len(drifted)} staged file(s) need `uv run ph dev tsa` alignment"
        ),
        details=drifted,
    )


def _check_cnf(
    rel_paths: Sequence[str],
    read_bytes: Callable[[str], bytes | None],
    *,
    added: Set[str] = frozenset(),
    audit_paths: dict[str, str] | None = None,
) -> CheckResult:
    details: list[str] = []
    count = 0
    for path in rel_paths:
        # Explicit audits may name files in another checkout. Apply policy
        # to that checkout's relative paths while reporting the actual files.
        rel = audit_paths[path] if audit_paths is not None else path
        if not cnf.is_source(rel):
            continue
        strict = audit_paths is not None or cnf.is_strict(rel, added=rel in added)
        check_flags = rel not in cnf.FLAG_EXEMPT
        if not strict and not check_flags:
            continue
        raw = read_bytes(path)
        if raw is None:
            raise ValueError(f"Cannot read CNF source: {path}")
        count += 1
        text = raw.decode("utf-8", errors="replace")
        for issue in cnf.check_source(text, strict=strict, check_flags=check_flags):
            details.append(f"{path}:{issue.line}: [{issue.rule}] {issue.message}")
    return CheckResult(
        name="cnf",
        ok=not details,
        summary=f"{len(details)} violation(s) in {count} file(s) checked",
        details=details,
    )


def run_cnf(paths: Sequence[Path] | None = None) -> CheckResult:
    """Audit explicit paths strictly, or check the repository policy."""
    repo = resolve_repo_root()
    if paths:
        sources = {}
        for target in paths:
            root = target.resolve()
            # Match exclusions within the target checkout, never against
            # unrelated ancestors of an external file or directory.
            base = repo
            if not root.is_relative_to(repo):
                base = next(
                    (p for p in (root, *root.parents) if _is_repo_root(p)),
                    root if root.is_dir() else root.parent,
                )
            for source in cnf.sources(root, base):
                rel = source.relative_to(base).as_posix()
                sources[rel if base == repo else source.as_posix()] = rel
        return _check_cnf(
            sorted(sources),
            lambda path: (repo / path).read_bytes(),
            audit_paths=sources,
        )
    if not _is_repo_root(repo):
        raise ValueError("Pass explicit PATHS outside a PerfectHash checkout")
    return _check_cnf(_git_tracked_files(repo), lambda rel: (repo / rel).read_bytes())


def _check_raw_cstrings(
    root: Path,
    rel_paths: Sequence[str],
    read_bytes: Callable[[str], bytes | None],
    *,
    mode: LintMode,
    fix: bool,
) -> CheckResult | None:
    if not (root / raw_cstrings.COMPILED_TABLE_DIR).is_dir():
        return None
    if mode != "full" and not any(
        raw_cstrings.is_raw_cstring_related(rel) for rel in rel_paths
    ):
        return None

    if mode != "staged":
        count, changed_paths = raw_cstrings.sync_raw_cstrings(root, check=not fix)
        changed = [p.relative_to(root).as_posix() for p in changed_paths]
        if fix:
            summary = (
                f"updated {len(changed)} of {count} RawCString header(s)"
                if changed
                else f"verified {count} RawCString header(s)"
            )
            return CheckResult(
                name="raw-c-strings", ok=True, summary=summary, details=changed
            )
        return CheckResult(
            name="raw-c-strings",
            ok=not changed,
            summary=(
                f"verified {count} RawCString header(s)"
                if not changed
                else f"{len(changed)} RawCString header(s) out of sync "
                "(run `uv run ph dev raw-c-strings`)"
            ),
            details=changed,
        )

    def read_text(rel: str) -> str | None:
        raw = read_bytes(rel)
        return None if raw is None else raw.decode("utf-8")

    count, drifted = raw_cstrings.check_raw_cstring_texts(
        root, read_text, known_files=_git_index_files(root)
    )
    return CheckResult(
        name="raw-c-strings",
        ok=not drifted,
        summary=(
            f"verified {count} RawCString header(s)"
            if not drifted
            else f"{len(drifted)} RawCString header(s) out of sync in index "
            "(run `uv run ph dev raw-c-strings` and stage them)"
        ),
        details=drifted,
    )


def _materialize_staged_subset(
    root: Path,
    rel_paths: Sequence[str],
    read_bytes: Callable[[str], bytes | None],
) -> tempfile.TemporaryDirectory[str]:
    tmpdir = tempfile.TemporaryDirectory(prefix="ph-precommit-")
    base = Path(tmpdir.name)
    pyproject = read_bytes("pyproject.toml")
    if pyproject is not None:
        (base / "pyproject.toml").write_bytes(pyproject)
    for rel in rel_paths:
        raw = read_bytes(rel)
        if raw is None:
            continue
        dest = base / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    return tmpdir


def _run_external(cmd: Sequence[str], *, cwd: Path) -> tuple[bool, list[str]]:
    proc = subprocess.run(
        list(cmd),
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        env=_clean_env(),
    )
    combined = "\n".join(
        part.strip() for part in (proc.stdout, proc.stderr) if part.strip()
    )
    lines = [line for line in combined.splitlines() if line.strip()]
    return proc.returncode == 0, lines


def _check_python_style(
    root: Path,
    rel_paths: Sequence[str],
    read_bytes: Callable[[str], bytes | None],
    *,
    partially_staged: set[str],
    fix: bool,
) -> list[CheckResult]:
    managed_ruff = [
        rel
        for rel in rel_paths
        if _is_managed_python(rel)
        and (rel == "pyproject.toml" or rel.endswith((".py", ".pyi")))
    ]
    managed_black = [rel for rel in managed_ruff if rel.endswith((".py", ".pyi"))]
    syntax_only = [
        rel for rel in rel_paths if rel.endswith(".py") and not _is_managed_python(rel)
    ]

    results: list[CheckResult] = []
    if not managed_ruff and not syntax_only:
        return results

    py_targets = [*managed_ruff, *syntax_only]
    needs_temp = bool(partially_staged.intersection(py_targets))
    temp_ctx = (
        _materialize_staged_subset(root, py_targets, read_bytes) if needs_temp else None
    )
    work_root = Path(temp_ctx.name) if temp_ctx is not None else root

    try:
        ruff_cmd = _tool_cmd("ruff")
        black_cmd = _tool_cmd("black") if managed_black else None

        if fix and temp_ctx is None:
            if ruff_cmd is not None and managed_ruff:
                _run_external(
                    [*ruff_cmd, "check", "--fix", *managed_ruff], cwd=work_root
                )
            if black_cmd is not None and managed_black:
                _run_external([*black_cmd, "--quiet", *managed_black], cwd=work_root)

        if ruff_cmd is None:
            results.append(
                CheckResult(
                    name="ruff",
                    ok=False,
                    summary=(
                        "ruff is not installed "
                        "(run `env -u PYTHONPATH uv sync --group dev`)"
                    ),
                )
            )
        else:
            ruff_ok = True
            ruff_details: list[str] = []
            if managed_ruff:
                ok_part, lines = _run_external(
                    [*ruff_cmd, "check", *managed_ruff], cwd=work_root
                )
                ruff_ok = ruff_ok and ok_part
                if not ok_part:
                    ruff_details.extend(lines)
            if syntax_only:
                ok_syn, lines_syn = _run_external(
                    [*ruff_cmd, "check", "--select", "E9,F63,F7", *syntax_only],
                    cwd=work_root,
                )
                ruff_ok = ruff_ok and ok_syn
                if not ok_syn:
                    ruff_details.extend(lines_syn)
            total = len(managed_ruff) + len(syntax_only)
            results.append(
                CheckResult(
                    name="ruff",
                    ok=ruff_ok,
                    summary=(
                        f"checked {total} file(s)"
                        if ruff_ok
                        else "ruff check reported lint errors"
                    ),
                    details=ruff_details,
                )
            )

        if managed_black:
            if black_cmd is None:
                results.append(
                    CheckResult(
                        name="black",
                        ok=False,
                        summary=(
                            "black is not installed "
                            "(run `env -u PYTHONPATH uv sync --group dev`)"
                        ),
                    )
                )
            else:
                black_ok, black_lines = _run_external(
                    [*black_cmd, "--check", "--quiet", *managed_black], cwd=work_root
                )
                if not black_ok and not black_lines:
                    _, black_lines = _run_external(
                        [*black_cmd, "--check", *managed_black], cwd=work_root
                    )
                results.append(
                    CheckResult(
                        name="black",
                        ok=black_ok,
                        summary=(
                            f"checked {len(managed_black)} file(s)"
                            if black_ok
                            else "black reported unformatted Python files"
                        ),
                        details=[] if black_ok else black_lines,
                    )
                )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    return results


def _check_mypy(
    root: Path,
    rel_paths: Sequence[str],
    *,
    mode: LintMode,
) -> CheckResult | None:
    if not (root / "python" / "perfecthash").is_dir():
        return None
    if mode != "full" and not any(
        rel == "pyproject.toml" or rel.startswith("python/") for rel in rel_paths
    ):
        return None
    mypy_cmd = _tool_cmd("mypy")
    if mypy_cmd is None:
        return CheckResult(
            name="mypy",
            ok=False,
            summary=(
                "mypy is not installed " "(run `env -u PYTHONPATH uv sync --group dev`)"
            ),
        )
    ok, lines = _run_external([*mypy_cmd, "python"], cwd=root)
    return CheckResult(
        name="mypy",
        ok=ok,
        summary="mypy python passed" if ok else "mypy reported type errors",
        details=[] if ok else lines,
    )


def _js_input_type(rel_path: str) -> str:
    if rel_path.endswith(".mjs") or rel_path.startswith(
        "python/perfecthash/ui/assets/"
    ):
        return "module"
    return "commonjs"


def _check_js_syntax(
    rel_paths: Sequence[str],
    read_bytes: Callable[[str], bytes | None],
) -> CheckResult | None:
    targets = [rel for rel in rel_paths if _is_managed_js(rel)]
    if not targets:
        return None
    node = shutil.which("node")
    if node is None:
        return CheckResult(
            name="js-syntax",
            ok=True,
            summary="skipped (node not installed)",
        )

    def check_one(rel: str) -> str | None:
        raw = read_bytes(rel)
        if raw is None:
            return None
        input_type = _js_input_type(rel)
        proc = subprocess.run(
            [node, f"--input-type={input_type}", "--check"],
            input=raw,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            return None
        output = (proc.stderr or proc.stdout).decode("utf-8", errors="replace").strip()
        lines = output.splitlines()
        first = lines[0] if lines else "syntax error"
        return f"{rel}: {first}"

    with ThreadPoolExecutor(max_workers=min(8, len(targets))) as pool:
        failures = [err for err in pool.map(check_one, targets) if err is not None]

    return CheckResult(
        name="js-syntax",
        ok=not failures,
        summary=(
            f"checked {len(targets)} JS/MJS file(s)"
            if not failures
            else f"{len(failures)} JS/MJS syntax error(s)"
        ),
        details=failures,
    )


def _check_rustfmt(
    root: Path,
    rel_paths: Sequence[str],
    *,
    mode: LintMode,
    fix: bool,
) -> CheckResult | None:
    manifest = root / "rust" / "Cargo.toml"
    if not manifest.is_file():
        return None
    if mode != "full" and not any(
        rel.startswith("rust/") and (rel.endswith(".rs") or rel.endswith("Cargo.toml"))
        for rel in rel_paths
    ):
        return None

    cargo = shutil.which("cargo")
    if cargo is None:
        return CheckResult(
            name="rustfmt",
            ok=True,
            summary="skipped (cargo not installed)",
        )
    probe = subprocess.run(
        [cargo, "fmt", "--version"],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        return CheckResult(
            name="rustfmt",
            ok=True,
            summary="skipped (rustfmt component not installed)",
        )

    cmd = [cargo, "fmt", "--manifest-path", str(manifest), "--all"]
    if not fix:
        cmd.extend(["--", "--check"])
    ok, lines = _run_external(cmd, cwd=root)
    return CheckResult(
        name="rustfmt",
        ok=ok,
        summary="cargo fmt passed" if ok else "cargo fmt --check reported drift",
        details=[] if ok else lines,
    )


def run_lint(
    root: Path | None = None,
    *,
    paths: Sequence[Path] | None = None,
    staged: bool = False,
    fix: bool = False,
) -> LintReport:
    """Run repository lint, formatting and structural consistency checks."""
    if staged and fix:
        raise ValueError("--fix cannot be combined with --staged")
    if staged and paths:
        raise ValueError("Cannot pass explicit paths together with --staged")

    repo = (resolve_repo_root() if root is None else root).resolve()
    if root is None and not paths and not _is_repo_root(repo):
        raise ValueError(
            "Run `ph dev lint` from a PerfectHash checkout or pass explicit PATHS"
        )
    mode: LintMode
    partially_staged: set[str] = set()

    if staged:
        mode = "staged"
        rel_paths = _git_staged_files(repo)
        if not rel_paths:
            return LintReport(ok=True, mode=mode, fixed=False, checks=[])
        partially_staged = _git_partially_staged(repo, rel_paths)
        staged_set = set(rel_paths)

        def read_bytes(rel: str) -> bytes | None:
            if rel in staged_set:
                return _read_staged_bytes(repo, rel)
            committed = _read_staged_bytes(repo, rel)
            if committed is not None:
                return committed
            disk = repo / rel
            return disk.read_bytes() if disk.is_file() else None

    elif paths:
        mode = "paths"
        tracked = _git_tracked_files(repo)
        expanded: list[str] = []
        for raw_path in paths:
            resolved = raw_path.resolve()
            try:
                rel_target = resolved.relative_to(repo).as_posix()
            except ValueError as exc:
                raise ValueError(
                    f"Path lies outside repository root {repo}: {raw_path}"
                ) from exc
            if resolved == repo or rel_target == ".":
                expanded.extend(tracked)
            elif resolved.is_dir():
                prefix = f"{rel_target}/"
                expanded.extend(item for item in tracked if item.startswith(prefix))
            elif resolved.is_file():
                expanded.append(rel_target)
        rel_paths = list(dict.fromkeys(expanded))

        def read_bytes(rel: str) -> bytes | None:
            disk = repo / rel
            return disk.read_bytes() if disk.is_file() else None

    else:
        mode = "full"
        rel_paths = _git_tracked_files(repo)

        def read_bytes(rel: str) -> bytes | None:
            disk = repo / rel
            return disk.read_bytes() if disk.is_file() else None

    full_tree = mode == "full"
    checks: list[CheckResult] = []

    checks.append(_check_hygiene(repo, rel_paths, read_bytes, full_tree=full_tree))

    fw = _check_filework(rel_paths, read_bytes, full_tree=full_tree)
    if fw is not None:
        checks.append(fw)

    tsa_res = _check_tsa(repo, rel_paths, read_bytes, mode=mode, fix=fix)
    if tsa_res is not None:
        checks.append(tsa_res)

    added = set(_git_staged_files(repo, added_only=True)) if staged else set()
    checks.append(_check_cnf(rel_paths, read_bytes, added=added))

    raw_res = _check_raw_cstrings(repo, rel_paths, read_bytes, mode=mode, fix=fix)
    if raw_res is not None:
        checks.append(raw_res)

    checks.extend(
        _check_python_style(
            repo,
            rel_paths,
            read_bytes,
            partially_staged=partially_staged,
            fix=fix,
        )
    )

    mypy_res = _check_mypy(repo, rel_paths, mode=mode)
    if mypy_res is not None:
        checks.append(mypy_res)

    js_res = _check_js_syntax(rel_paths, read_bytes)
    if js_res is not None:
        checks.append(js_res)

    rust_res = _check_rustfmt(repo, rel_paths, mode=mode, fix=fix)
    if rust_res is not None:
        checks.append(rust_res)

    return LintReport(
        ok=all(item.ok for item in checks),
        mode=mode,
        fixed=fix,
        checks=checks,
    )


def _render_common_hook_shim() -> str:
    return (
        "#!/usr/bin/env bash\n"
        f"{MANAGED_HOOK_MARKER}\n"
        "set -euo pipefail\n"
        'TOP="$(git rev-parse --show-toplevel)"\n'
        'if [[ -x "${TOP}/.githooks/pre-commit" ]]; then\n'
        '  exec "${TOP}/.githooks/pre-commit" "$@"\n'
        "fi\n"
    )


def install_hooks(
    root: Path | None = None, *, check: bool = False, force: bool = False
) -> dict[str, Any]:
    """Configure local Git pre-commit hooks for the checkout and its worktrees."""
    repo = (resolve_repo_root() if root is None else root).resolve()
    tracked_hook = repo / ".githooks" / "pre-commit"
    if not tracked_hook.is_file():
        raise ValueError(f"Missing tracked pre-commit hook: {tracked_hook}")

    common_proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=True,
    )
    common_dir = Path(common_proc.stdout.strip())
    if not common_dir.is_absolute():
        common_dir = (repo / common_dir).resolve()

    hooks_path_proc = subprocess.run(
        ["git", "-C", str(repo), "config", "--get", "core.hooksPath"],
        capture_output=True,
        text=True,
        check=False,
    )
    current_hooks_path = hooks_path_proc.stdout.strip()
    common_hook = common_dir / "hooks" / "pre-commit"
    shim_text = _render_common_hook_shim()

    shim_installed = False
    if common_hook.is_file():
        existing = common_hook.read_text(encoding="utf-8", errors="replace")
        shim_installed = MANAGED_HOOK_MARKER in existing

    configured = current_hooks_path == ".githooks" and shim_installed
    if check:
        return {
            "configured": configured,
            "hooks_path": current_hooks_path or None,
            "tracked_hook": str(tracked_hook),
            "common_hook": str(common_hook),
            "common_shim_installed": shim_installed,
        }

    common_hook.parent.mkdir(parents=True, exist_ok=True)
    if common_hook.exists() and not shim_installed and not force:
        raise RuntimeError(
            f"Refusing to overwrite existing custom hook {common_hook} without --force"
        )

    if os.name != "nt":
        for name in ("pre-commit", "post-commit", "post-rewrite"):
            candidate = repo / ".githooks" / name
            if candidate.is_file():
                mode_bits = candidate.stat().st_mode
                candidate.chmod(mode_bits | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    subprocess.run(
        ["git", "-C", str(repo), "config", "--local", "core.hooksPath", ".githooks"],
        check=True,
    )
    wt_cfg = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "config",
            "--bool",
            "--get",
            "extensions.worktreeConfig",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if wt_cfg.returncode == 0 and wt_cfg.stdout.strip() == "true":
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "config",
                "--worktree",
                "core.hooksPath",
                ".githooks",
            ],
            check=True,
        )

    common_hook.write_text(shim_text, encoding="utf-8", newline="\n")
    if os.name != "nt":
        mode_bits = common_hook.stat().st_mode
        common_hook.chmod(mode_bits | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    return {
        "configured": True,
        "hooks_path": ".githooks",
        "tracked_hook": str(tracked_hook),
        "common_hook": str(common_hook),
        "common_shim_installed": True,
    }
