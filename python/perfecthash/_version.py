# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import re
import subprocess
from importlib.metadata import Distribution, PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

FALLBACK_VERSION = "1.0.0"
PACKAGE_DISTRIBUTION_NAME = "tpn-perfecthash"
_VERSION_PATTERN = re.compile(
    r"^(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){1,3}(rc(0|[1-9][0-9]*))?$"
)


def _normalize_version(value: str | None) -> str | None:
    if value is None:
        return None

    normalized = re.sub(r"-rc\.?([0-9]+)$", r"rc\1", value.removeprefix("v"))

    if _VERSION_PATTERN.fullmatch(normalized):
        return normalized

    return None


def _source_checkout_root() -> Path | None:
    module_path = Path(__file__).resolve()

    for candidate in module_path.parents:
        pyproject = candidate / "pyproject.toml"
        package_dir = candidate / "python" / "perfecthash"
        if module_path.is_relative_to(package_dir) and pyproject.is_file():
            return candidate

    return None


def _git_output(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None

    if result.returncode != 0:
        return None

    output = result.stdout.strip()
    return output or None


def _resolve_version_from_git(root: Path) -> str | None:
    description = _git_output(root, "describe", "--tags", "--match", "v[0-9]*")
    if description is None:
        return None
    # Keep the nearest release or RC on commits after a tag.
    return _normalize_version(re.sub(r"-[0-9]+-g[0-9a-f]+$", "", description))


def _version_override() -> str | None:
    for env_name in (
        "PERFECTHASH_PYTHON_VERSION",
        "PERFECTHASH_VERSION_OVERRIDE",
        "PERFECTHASH_CONDA_VERSION",
    ):
        value = os.environ.get(env_name)
        normalized = _normalize_version(value)
        if normalized is not None:
            return normalized
        if env_name == "PERFECTHASH_PYTHON_VERSION" and value is not None:
            raise ValueError(f"Invalid PERFECTHASH_PYTHON_VERSION: {value!r}")
    return None


def resolve_build_version() -> str:
    override = _version_override()
    if override is not None:
        return override

    root = _source_checkout_root()
    if root is not None:
        # Match Hatch's version when running from an unpacked source archive.
        if (root / "PKG-INFO").is_file() and not (root / ".git").exists():
            normalized = _normalize_version(Distribution.at(root).version)
        else:
            normalized = _resolve_version_from_git(root)
        if normalized is not None:
            return normalized

    return FALLBACK_VERSION


def resolve_runtime_version() -> str:
    override = _version_override()
    if override is not None:
        return override

    try:
        normalized = _normalize_version(package_version(PACKAGE_DISTRIBUTION_NAME))
        if normalized is not None:
            return normalized
    except PackageNotFoundError:
        pass

    return resolve_build_version()


__version__ = resolve_runtime_version()
