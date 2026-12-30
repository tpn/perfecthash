# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise the repaired wheel runtime policy independently of the build host."""

from pathlib import Path
from zipfile import ZipFile

import pytest

from perfecthash.dev import notices


def wheel_with_library(directory: Path, library: str) -> Path:
    wheel = directory / "sample.whl"
    with ZipFile(wheel, "w") as archive:
        for name in notices.NOTICES:
            archive.write(notices.ROOT / name, f"sample.dist-info/licenses/{name}")
        archive.writestr(library, b"test")
    return wheel


@pytest.mark.parametrize(
    "library",
    [
        "perfecthash/.dylibs/libiconv.2.dylib",
        "perfecthash/_native/lib/libiconv.so",
        "tpn_perfecthash.libs/libiconv-beef1234.so.2.6.1",
        r"perfecthash\_native\bin\LIBICONV-2.DLL",
        "tpn_perfecthash.libs/iconv-0123456789abcdef0123456789abcdef.dll",
        "libreadline.so.8",
        "libintl.8.dylib",
        "libgmp.so.10",
        "unknown.dll",
    ],
)
def test_reject_unreviewed_runtime(tmp_path: Path, library: str) -> None:
    with pytest.raises(SystemExit, match="unexpected bundled library") as error:
        notices.verify(wheel_with_library(tmp_path, library))
    assert library.replace("\\", "/") in str(error.value).replace("\\", "/")


@pytest.mark.parametrize(
    "library",
    [
        "perfecthash/_native/lib/libPerfectHashOnlineCore.so",
        "perfecthash/.dylibs/libLLVM.23.1.dylib",
        "perfecthash/.dylibs/libc++.1.0.dylib",
        "tpn_perfecthash.libs/libLLVM-7e5a0f6d.so.22.1",
        "tpn_perfecthash.libs/libxml2-cc23c84f.so.2.9.7",
        "perfecthash/_native/bin/PerfectHashLLVM.dll",
        "tpn_perfecthash.libs/MSVCP140-0123456789abcdef0123456789abcdef.dll",
        "notices/libiconv.txt",
    ],
)
def test_reviewed_runtime(tmp_path: Path, library: str) -> None:
    notices.verify(wheel_with_library(tmp_path, library))
