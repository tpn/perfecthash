#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Download and unpack pinned NVIDIA CUDA 13.5.1 build redistributables."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REDIST_BASE_URL = "https://developer.download.nvidia.com/compute/cuda/redist"
MANIFEST_NAME = "redistrib_13.5.1.json"
MANIFEST_SHA256 = (
    "81f1329f2a63653bbc90ca8c4bdbb818490faa2f44073e48085fb72fe8bff443"
)
# PerfectHashCuda uses only the header-only Philox device routines from cuRAND.
FULL_PACKAGES = ("cuda_nvcc", "cuda_crt", "cuda_cudart", "cccl", "libnvvm")
HEADER_ONLY_PACKAGES = ("libcurand",)


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        if not newurl.lower().startswith("https://"):
            raise urllib.error.URLError(f"Refusing non-HTTPS redirect: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def detect_redist_platform() -> str:
    machine = platform.machine().lower()
    if sys.platform == "linux":
        if machine in {"x86_64", "amd64"}:
            return "linux-x86_64"
        if machine in {"aarch64", "arm64"}:
            return "linux-sbsa"
    elif sys.platform == "win32":
        if machine in {"amd64", "x86_64"}:
            return "windows-x86_64"
        if machine in {"arm64", "aarch64"}:
            return "windows-arm64"
    raise SystemExit(
        f"Unsupported platform for CUDA redistributables: {sys.platform}/{machine}"
    )


def fetch_https_bytes(url: str, *, expected_sha256: str) -> bytes:
    if not url.lower().startswith("https://"):
        raise ValueError(f"Expected HTTPS URL, got {url}")
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            with opener.open(url, timeout=120) as response:
                data = response.read()
            digest = hashlib.sha256(data).hexdigest().lower()
            if digest != expected_sha256.lower():
                raise RuntimeError(
                    f"SHA-256 mismatch for {url}: "
                    f"expected {expected_sha256}, got {digest}"
                )
            return data
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(2 * attempt)
    assert last_exc is not None
    raise last_exc


def extract_archive(archive: Path, dest: Path, *, headers_only: bool) -> None:
    tar_exe = shutil.which("tar.exe" if sys.platform == "win32" else "tar")
    if not tar_exe:
        raise RuntimeError("Missing system 'tar' executable for CUDA extraction")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix="cuda-pkg-") as staging:
        stage_path = Path(staging)
        subprocess.run(
            [
                tar_exe,
                "-xf",
                str(archive),
                "-C",
                str(stage_path),
                "--strip-components=1",
            ],
            check=True,
        )
        for child in sorted(stage_path.iterdir()):
            if headers_only and child.name not in {"include", "LICENSE"}:
                continue
            target = dest / child.name
            if child.is_dir():
                shutil.copytree(child, target, symlinks=True, dirs_exist_ok=True)
            else:
                shutil.copy2(child, target, follow_symlinks=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        required=True,
        help="Destination root directory for the unpacked CUDA toolkit.",
    )
    parser.add_argument(
        "--platform",
        default=None,
        help=(
            "Override NVIDIA redist platform key "
            "(e.g. linux-x86_64, linux-sbsa, windows-x86_64)."
        ),
    )
    args = parser.parse_args(argv)

    redist_platform = args.platform or detect_redist_platform()
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)

    manifest_url = f"{REDIST_BASE_URL}/{MANIFEST_NAME}"
    print(f"==> Fetching {manifest_url} ({redist_platform})", flush=True)
    manifest_raw = fetch_https_bytes(manifest_url, expected_sha256=MANIFEST_SHA256)
    manifest = json.loads(manifest_raw)

    with tempfile.TemporaryDirectory(dir=dest.parent, prefix="cuda-dl-") as dl_dir:
        dl_root = Path(dl_dir)
        for pkg_name in (*FULL_PACKAGES, *HEADER_ONLY_PACKAGES):
            pkg_entry = manifest[pkg_name][redist_platform]
            rel_path = str(pkg_entry["relative_path"])
            sha256 = str(pkg_entry["sha256"])
            url = f"{REDIST_BASE_URL}/{rel_path}"
            filename = Path(rel_path).name
            print(f"==> Installing {pkg_name} ({filename})", flush=True)
            archive_path = dl_root / filename
            archive_path.write_bytes(fetch_https_bytes(url, expected_sha256=sha256))
            extract_archive(
                archive_path,
                dest,
                headers_only=(pkg_name in HEADER_ONLY_PACKAGES),
            )
            archive_path.unlink()

    if sys.platform == "linux":
        # nvcc.profile searches $(TOP)/lib64 while the redist archives unpack lib/.
        lib64 = dest / "lib64"
        if not lib64.exists() and (dest / "lib").is_dir():
            os.symlink("lib", lib64)

    nvcc_name = "nvcc.exe" if sys.platform == "win32" else "nvcc"
    nvcc_path = dest / "bin" / nvcc_name
    if not nvcc_path.is_file():
        raise RuntimeError(f"Expected CUDA compiler missing at {nvcc_path}")
    subprocess.run([str(nvcc_path), "--version"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
