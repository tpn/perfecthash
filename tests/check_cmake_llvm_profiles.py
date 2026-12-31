# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Check LLVM requirements without depending on the host's installed LLVM."""

import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    cmake, root, cc, cxx, generator, *options = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="ph-llvm-profiles-") as tmp:
        old = Path(tmp) / "llvm14"
        old.mkdir()
        (old / "LLVMConfig.cmake").write_text("set(LLVM_PACKAGE_VERSION 14.0.0)\n")
        missing = "-DCMAKE_DISABLE_FIND_PACKAGE_LLVM=ON"
        for profile, discovery, required in (
            ("online-llvm-jit", missing, True),
            ("online-rawdog-and-llvm-jit", missing, True),
            ("online-rawdog-llvm", f"-DLLVM_DIR={old}", True),
            ("full", missing, False),
            ("online-rawdog-jit", missing, False),
        ):
            result = subprocess.run(
                [
                    cmake,
                    "-S",
                    root,
                    "-B",
                    str(Path(tmp) / profile),
                    "-G",
                    generator,
                    *options,
                    f"-DCMAKE_C_COMPILER={cc}",
                    f"-DCMAKE_CXX_COMPILER={cxx}",
                    "-DPERFECTHASH_ENABLE_TESTS=OFF",
                    "-DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF",
                    "-DPERFECTHASH_USE_CUDA=OFF",
                    f"-DPERFECTHASH_BUILD_PROFILE={profile}",
                    discovery,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=90,
            )
            output = " ".join(result.stdout.split())
            if required:
                if not result.returncode or "requires LLVM 15 or newer" not in output:
                    raise AssertionError(
                        f"{profile} should reject LLVM configuration:\n{result.stdout}"
                    )
            elif result.returncode:
                raise AssertionError(
                    f"{profile} should work without LLVM:\n{result.stdout}"
                )


if __name__ == "__main__":
    main()
