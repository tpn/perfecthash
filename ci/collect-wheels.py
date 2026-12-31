#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Collect and validate the complete five-platform wheel set for a release."""

from __future__ import annotations

import pathlib
import shutil
import sys

EXPECTED_PLATFORMS = {
    "manylinux_2_28_x86_64",
    "manylinux_2_28_aarch64",
    "macos_arm64",
    "macos_x86_64",
    "win_amd64",
}


def classify_platform(name: str) -> str:
    if "manylinux_2_28_x86_64" in name:
        return "manylinux_2_28_x86_64"
    if "manylinux_2_28_aarch64" in name:
        return "manylinux_2_28_aarch64"
    if "macosx_" in name and name.endswith("_arm64.whl"):
        return "macos_arm64"
    if "macosx_" in name and name.endswith("_x86_64.whl"):
        return "macos_x86_64"
    if name.endswith("-win_amd64.whl"):
        return "win_amd64"
    raise SystemExit(f"Unrecognized wheel platform tag: {name}")


def main(argv: list[str]) -> int:
    if len(argv) != 4 or not argv[1]:
        raise SystemExit(
            "Usage: collect-wheels.py <release_version> <artifacts_dir> <dest_dir>"
        )
    version = argv[1]
    artifacts_dir = pathlib.Path(argv[2])
    dest_dir = pathlib.Path(argv[3])
    if dest_dir.exists() and any(dest_dir.iterdir()):
        raise SystemExit(f"Destination directory must be empty: {dest_dir}")
    dest_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"tpn_perfecthash-{version}-"
    wheels = sorted(artifacts_dir.rglob("*.whl"))
    seen_names: set[str] = set()
    matched_platforms: set[str] = set()

    for wheel in wheels:
        name = wheel.name
        if name in seen_names:
            raise SystemExit(f"Duplicate wheel filename in artifacts: {name}")
        if not name.startswith(prefix):
            raise SystemExit(
                f"Unexpected wheel version in artifacts: {name} "
                f"(expected prefix {prefix})"
            )
        platform = classify_platform(name)
        if platform in matched_platforms:
            raise SystemExit(f"Multiple wheels matched platform {platform}: {name}")
        seen_names.add(name)
        matched_platforms.add(platform)
        shutil.copy2(wheel, dest_dir / name)

    missing = sorted(EXPECTED_PLATFORMS - matched_platforms)
    if missing or len(seen_names) != len(EXPECTED_PLATFORMS):
        count = len(EXPECTED_PLATFORMS)
        raise SystemExit(
            f"Expected {count} distinct platform wheels for {version}, "
            f"got {len(seen_names)} (missing: {missing})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
