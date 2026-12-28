# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Generate source inventories and compare public names with the API chapters."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .._repo import resolve_repo_root
from .bindings import python_api, python_exports, rust, wasm
from .c_headers import c_headers
from .native import errors, etw, flags

REPO_ROOT = resolve_repo_root()
GUIDE_DIR = REPO_ROOT / "docs/guide"

type Surface = dict[str, Any] | list[dict[str, Any]]
SURFACES: dict[str, Callable[[Path], Surface]] = {
    "c_headers": c_headers,
    "errors": errors,
    "flags": flags,
    "etw": etw,
    "python": python_api,
    "wasm": wasm,
    "rust": rust,
}


def inventory(surface: str = "all", *, root: Path = REPO_ROOT) -> Surface:
    """Return one surface, or an object keyed by surface for the entire tree."""
    if surface == "all":
        return {name: extract(root) for name, extract in SURFACES.items()}
    if surface not in SURFACES:
        raise ValueError(f"Unknown inventory surface: {surface}")
    return SURFACES[surface](root)


_REQUIRED_ABI = {
    "PerfectHashOnlineRawdog.h",
    "PerfectHashOnlineJit.h",
    "PerfectHashWasm.h",
    "PhDict.h",
    "PhString.h",
}


def required_symbols(root: Path = REPO_ROOT) -> set[str]:
    """List public names, qualifying methods and nested types by their owners."""
    names = set(python_exports(root))
    names.update(item["symbol"] for item in errors(root))
    for header in c_headers(root):
        if header["name"] in _REQUIRED_ABI:
            names.update(
                fn["name"] for fn in header["functions"] if fn["kind"] == "function"
            )
        if header["name"].endswith((".hpp", ".cuh")):
            for cls in header["classes"]:
                names.add(cls["name"])
                for nested in cls.get("nested_types", []):
                    if nested.get("kind") in {"class", "struct"}:
                        names.add(f"{cls['name']}::{nested['name']}")
            names.update(
                s["name"] for s in header["structs"] if s.get("kind") == "struct"
            )

    names.update(
        item["qualified_name"]
        for item in rust(root)
        if item["crate"] == "perfecthash"
        and item["exported"]
        and item["kind"] != "const"
    )
    return names


def check_api_coverage(
    guide_dir: Path = GUIDE_DIR, *, root: Path = REPO_ROOT
) -> list[str]:
    """Return sorted missing names, ignoring substrings and HTML comments."""
    api = guide_dir / "api"
    if not api.is_dir():
        raise ValueError(f"Missing API directory: {api}")
    documented: set[str] = set()
    for page in sorted(api.rglob("*.qmd")):
        text = re.sub(r"<!--.*?-->", "", page.read_text(encoding="utf-8"), flags=re.S)
        documented.update(re.findall(r"\w+", text))
        documented.update(re.findall(r"(?=(\b\w+::\w+\b))", text))
    return sorted(required_symbols(root) - documented)
