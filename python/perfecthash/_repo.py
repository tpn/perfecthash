# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Locate a PerfectHash source checkout from editable or wheel installs."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _is_repo_root(candidate: Path) -> bool:
    return (
        (candidate / "pyproject.toml").is_file()
        and (candidate / "LICENSE").is_file()
        and (
            (candidate / "include" / "PerfectHash").is_dir()
            or (candidate / "docs" / "guide").is_dir()
        )
    )


def resolve_repo_root(anchor: str | Path | None = None) -> Path:
    """Return the enclosing PerfectHash checkout root, or fall back to cwd."""
    candidates: list[Path] = []
    env_root = os.environ.get("PERFECTHASH_REPO_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    if anchor is not None:
        candidates.append(Path(anchor))
    candidates.append(Path(__file__))
    candidates.append(Path.cwd())
    for arg in sys.argv:
        if arg and not arg.startswith("-"):
            candidates.append(Path(arg))

    seen: set[Path] = set()
    for raw in candidates:
        try:
            resolved = raw.resolve()
        except OSError:
            continue
        for parent in (resolved, *resolved.parents):
            if parent in seen:
                continue
            seen.add(parent)
            if _is_repo_root(parent):
                return parent

    return Path.cwd().resolve()
