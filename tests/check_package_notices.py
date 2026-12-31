# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check notice placement in archives and parent CMake projects."""

import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PackageNoticesTest(unittest.TestCase):
    def test_nested_install(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            build = source / "build"
            prefix = source / "install"
            parent = "share/doc/Parent"
            (source / "LICENSE").write_bytes(b"Parent license")
            (source / "CMakeLists.txt").write_text(
                """cmake_minimum_required(VERSION 3.20)
project(Parent C CXX)
include(GNUInstallDirs)
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DOCDIR}")
add_subdirectory("${PERFECTHASH_SOURCE}" perfecthash)
"""
            )
            subprocess.run(
                [
                    "cmake",
                    "-S",
                    source,
                    "-B",
                    build,
                    "-G",
                    "Ninja",
                    f"-DPERFECTHASH_SOURCE={ROOT}",
                    f"-DCMAKE_INSTALL_PREFIX={prefix}",
                    f"-DCMAKE_INSTALL_DOCDIR={parent}",
                    "-DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit",
                    "-DPERFECTHASH_ENABLE_INSTALL=ON",
                    "-DPERFECTHASH_ENABLE_LLVM=OFF",
                ],
                check=True,
            )
            # The install includes the SDK archives as well as the core.
            subprocess.run(["cmake", "--build", build], check=True)
            subprocess.run(["cmake", "--install", build], check=True)
            self.assertEqual(
                (prefix / parent / "LICENSE").read_bytes(), b"Parent license"
            )
            self.assertFalse((prefix / parent / "THIRD-PARTY-NOTICES.md").exists())
            for name in ("LICENSE", "THIRD-PARTY-NOTICES.md"):
                self.assertEqual(
                    (prefix / "share/doc/PerfectHash" / name).read_bytes(),
                    (ROOT / name).read_bytes(),
                )

    def test_unknown_release_artifact(self):
        checker = ROOT / "python/perfecthash/dev/notices.py"
        with tempfile.TemporaryDirectory() as directory:
            with zipfile.ZipFile(Path(directory) / "release.zip", "w") as archive:
                for name in ("LICENSE", "THIRD-PARTY-NOTICES.md"):
                    archive.write(ROOT / name, f"package/{name}")
            (Path(directory) / "extra.tar.xz").touch()
            result = subprocess.run(
                [sys.executable, str(checker), directory],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("extra.tar.xz", result.stderr)

    def test_allowed_cuda_plugin_in_wheel(self):
        checker = ROOT / "python/perfecthash/dev/notices.py"
        with tempfile.TemporaryDirectory() as directory:
            for name in ("libPerfectHashCuda.so", "PerfectHashCuda.dll"):
                with self.subTest(name=name):
                    wheel = Path(directory) / "release.whl"
                    with zipfile.ZipFile(wheel, "w") as archive:
                        for notice in ("LICENSE", "THIRD-PARTY-NOTICES.md"):
                            archive.write(
                                ROOT / notice, f"ph.dist-info/licenses/{notice}"
                            )
                        archive.writestr(f"perfecthash/_native/lib/{name}", b"test")
                    result = subprocess.run(
                        [sys.executable, str(checker), directory],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_unexpected_wheel_runtime(self):
        checker = ROOT / "python/perfecthash/dev/notices.py"
        with tempfile.TemporaryDirectory() as directory:
            for name in ("libiconv.2.dylib", "libiconv-1234abcd.so.2", "iconv.dll"):
                with self.subTest(name=name):
                    wheel = Path(directory) / "release.whl"
                    with zipfile.ZipFile(wheel, "w") as archive:
                        for notice in ("LICENSE", "THIRD-PARTY-NOTICES.md"):
                            archive.write(
                                ROOT / notice, f"ph.dist-info/licenses/{notice}"
                            )
                        archive.writestr(f"ph.libs/{name}", b"test")
                    result = subprocess.run(
                        [sys.executable, str(checker), directory],
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        f"unexpected bundled library: ph.libs/{name}", result.stderr
                    )

    def test_notice_pair(self):
        checker = ROOT / "python/perfecthash/dev/notices.py"
        with tempfile.TemporaryDirectory() as directory:
            for second in ("package", "other"):
                with self.subTest(second=second):
                    with zipfile.ZipFile(
                        Path(directory) / "release.zip", "w"
                    ) as archive:
                        archive.write(ROOT / "LICENSE", "package/LICENSE")
                        notice = "THIRD-PARTY-NOTICES.md"
                        archive.write(ROOT / notice, f"{second}/{notice}")
                    result = subprocess.run(
                        [sys.executable, str(checker), directory],
                        capture_output=True,
                        text=True,
                    )
                    if second == "package":
                        self.assertEqual(result.returncode, 0, result.stderr)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("both license files together", result.stderr)


if __name__ == "__main__":
    unittest.main()
