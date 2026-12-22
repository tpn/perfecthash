# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Regenerate a table from the same path with different keys and widths."""

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def generate(keys, *flags):
    source.write_text("".join(f"{key}\n" for key in keys))
    subprocess.run([create, source, output, "Chm01", "MultiplyShiftRX",
                    "And", "1", "--Quiet", *flags], check=True, timeout=60)


create, = sys.argv[1:]
with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
    source = Path(tmp) / "K.txt"
    output = Path(tmp) / "tables"
    output.mkdir()
    name = "K_Chm01_MultiplyShiftRX_And"
    projected = output / name
    native = output / f"{name}_Native64"

    generate((1 << 61) + key for key in range(1, 129))
    before = {file.name: file.read_bytes() for file in projected.iterdir()
              if file.is_file()}
    if not any(file.endswith("_DownsizedKeys.c") for file in before):
        raise AssertionError("Expected a projected table")

    native_keys = [(1 << 62) + 3 * key for key in range(1, 129)]
    generate(native_keys, "--DisableImplicitKeyDownsizing")
    for file, data in before.items():
        if (projected / file).read_bytes() != data:
            raise AssertionError(f"Native generation overwrote {file}")

    if f"project({name})" not in (native / "CMakeLists.txt").read_text():
        raise AssertionError("Native directory suffix changed the CMake project")
    arrays = (native / f"{name}_Keys.c").read_text()
    words = re.findall(r"0x[0-9a-fA-F]+", arrays)
    if [int(word, 16) for word in words] != native_keys:
        raise AssertionError("Native C source does not contain the new keys")
    for pattern in ("*.py", "*.rs", "*.cu", "*_CppHeaderOnly*", "Cargo.toml",
                    "*_DownsizedKeys.c"):
        if not list(projected.glob(pattern)) or list(native.glob(pattern)):
            raise AssertionError(f"Unexpected generated artifacts for {pattern}")
