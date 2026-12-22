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

    declaration = f"extern const CPHDKEY {name}_DownsizedKeys[];"
    if declaration not in (projected / f"{name}.h").read_text():
        raise AssertionError("Missing projected keys declaration")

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
    omitted = set()
    for pattern in ("*.py", "*.rs", "*.cu", "*_CppHeaderOnly*", "Cargo.toml",
                    "*_DownsizedKeys.c"):
        files = list(projected.glob(pattern))
        if not files or list(native.glob(pattern)):
            raise AssertionError(f"Unexpected generated artifacts for {pattern}")
        omitted.update(path.name for path in files)
    for build in native.iterdir():
        if (build.name in ("Makefile", "CMakeLists.txt") or
                build.suffix in (".mk", ".vcxproj")):
            text = build.read_text(encoding="utf-8")
            for filename in omitted:
                if filename in text:
                    raise AssertionError(f"{build.name} references {filename}")

    # The same output directory also holds ordinary 32-bit tables.
    generate(range(1, 129))
    if list(projected.glob("*_DownsizedKeys.c")):
        raise AssertionError("32-bit regeneration left stale downsized keys")

    for directory in (native, projected):
        if declaration in (directory / f"{name}.h").read_text():
            raise AssertionError(f"Undefined downsized keys in {directory}")

    # A cached 32-vertex graph has room for only 16 edges. Grow the same
    # file without allowing a solver resize to hide an undersized cache.
    source = Path(tmp) / "Grow.txt"
    cache = Path(f"{source}:Chm01_MultiplyShiftRX_And.TableSize")
    flags = ("--UsePreviousTableSize", "--MaxNumberOfTableResizes=0",
             "--AttemptsBeforeTableResize=1024")
    # Two vertices would leave just one edge slot. Even a singleton
    # needs two slots for a valid mask.
    cache.write_bytes((2).to_bytes(8, "little"))
    generate([1], *flags)
    if int.from_bytes(cache.read_bytes(), "little") < 4:
        raise AssertionError("Reused a graph with one edge slot")

    for count, vertices in ((16, 32), (17, 64)):
        generate(range(1, count + 1), *flags)
        saved = int.from_bytes(cache.read_bytes(), "little")
        if saved != vertices:
            raise AssertionError(
                f"{count} keys cached {saved} vertices, expected {vertices}"
            )

    # The low word of each packed seed has only one hex digit. Direct
    # concatenation would yield 0x31 and 0x97, losing the word boundary.
    source.write_text("0\n0x100000000\n")
    subprocess.run([create, source, output, "Chm01", "Mulshrolate4RX", "And",
                    "1", "--Quiet", "--Seeds=1,3,0x01011d,7,9",
                    "--FixedAttempts=1"], check=True, timeout=60)
    table = f"{source.stem}_Chm01_Mulshrolate4RX_And"
    for extension in ("h", "cpp"):
        text = (output / table / f"{table}.{extension}").read_text()
        for pair, value in (("12", "300000001"), ("45", "900000007")):
            if f"#define {table.upper()}_SEED{pair} 0x{value}ULL" not in text:
                raise AssertionError(f"Incorrect packed seed {pair} in {extension}")
        if re.search(r"extern const CPHSEED64 .*_Seed(12|34);", text):
            raise AssertionError("Undefined seed exports in generated header")
