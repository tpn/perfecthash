# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Read the public, versioned fleet inputs shared by both documentation hubs."""

from __future__ import annotations

import json
import re
from typing import Any

from .._repo import resolve_repo_root
from .hardware_catalog import GPU_PROFILES

RECEIPTS = resolve_repo_root() / "docs" / "benchmarks" / "fleet"
# The site-wide check also sees the source viewer. The catalog and fleet
# snapshots additionally reject standalone device names.
FORBIDDEN_PUBLIC_TERMS = re.compile(
    r"\b(?:gr100|gr20\w|nvl72|sm[ _-]*10[._]7|(?:case|gal)\.tpn\.nyc)\b"
    r"|\bvera\s+\brubin\b|\bvera\s+olympus\b|\bvera_\w+\b"
    r"|/(?:mnt/(?:gds|raid0)|home/trentn)/|\b[\w.-]+\.(?:tpn\.nyc|nvidia\.internal)\b"
    r"|\b(?:ssh|host)\s+(?:nv[14]|bolt|volt|viper|tornado|spark|dgx|leopard|air|tiger)\b"
    r"|\bnclsc\b|\bdlcluster\b|\bperfwg\b",
    re.IGNORECASE,
)


# Catalogs also reject bare machine names. Preserve public product names
# and common phrases that contain the same words.
FORBIDDEN_CATALOG_TERMS = re.compile(
    FORBIDDEN_PUBLIC_TERMS.pattern
    + r"|\b(?:vera|rubin|olympus|nv[14]|volt|viper|tornado|leopard)\b"
    r"|(?<!ph )(?<!llvm[- ])\bbolt\b|\bdgx\b(?! spark\b)"
    r"|(?<!dgx )(?<!rtx )(?<!apache )\bspark\b"
    r"|(?<!macbook )\bair\b(?!-gapped\b)|\btiger\b(?! lake\b)",
    re.IGNORECASE,
)


def _read(group: str) -> dict[str, dict[str, Any]]:
    receipts = {}
    for path in sorted((RECEIPTS / group).glob("*.json")):
        raw = path.read_text(encoding="utf-8")
        if FORBIDDEN_CATALOG_TERMS.search(raw):
            raise ValueError(f"Private data in {path.name}")
        receipt = json.loads(raw)
        key = "hw_id" if group == "gpu" else "machine_id"
        if receipt["schema_version"] != "2.0" or receipt[key] != path.stem:
            raise ValueError(f"Unexpected fleet receipt: {path.name}")
        receipts[path.stem] = receipt
    if not receipts:
        raise ValueError(f"Missing {group} fleet receipts")
    return receipts


def gpu_receipts() -> list[dict[str, Any]]:
    receipts = _read("gpu")
    expected = {*GPU_PROFILES, "nvidia-gb300-workstation"}
    if receipts.keys() != expected:
        raise ValueError(
            f"Unexpected GPU coverage: {sorted(receipts.keys() ^ expected)}"
        )
    return list(receipts.values())


def sota_receipts() -> dict[str, dict[str, Any]]:
    return _read("sota")
