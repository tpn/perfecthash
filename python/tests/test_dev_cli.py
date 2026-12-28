# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Exercise developer commands and the standalone, system-Python build entry points."""

from __future__ import annotations

import importlib
import json
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from perfecthash.cli import app
from perfecthash.dev import cfg_rvas, codegen, notices, tsa, wasm_build

ROOT = Path(__file__).resolve().parents[2]
requires_repo = pytest.mark.skipif(
    not (ROOT / "scripts").is_dir(), reason="Requires the build scripts in a checkout"
)
runner = CliRunner()


def test_tsa_blocks_check_and_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "src" / "example.CUH"
    path.parent.mkdir()
    original = (
        b"#define A \t\\\r\n"
        b"  LongExpression()   \\\n"
        b"  Done()  \r\n"
        b'const char *value = "foo\\\n'
        b'bar"; // \xff\n'
        b"#define BROKEN \\\n"
        b"  still_broken \\"
    )
    path.write_bytes(original)
    untouched = tmp_path / "ignored.txt"
    untouched.write_bytes(original)
    args = ["dev", "tsa", str(tmp_path), "--format", "json"]
    checked = runner.invoke(app, [*args, "--check"])
    assert checked.exit_code == 1
    assert json.loads(checked.stdout) == {"checked": 1, "changed": [str(path)]}
    assert path.read_bytes() == original
    assert runner.invoke(app, args).exit_code == 0
    assert path.read_bytes() == (
        b"#define A          \\\r\n"
        b"  LongExpression() \\\n"
        b"  Done()  \r\n"
        b'const char *value = "foo\\\n'
        b'bar"; // \xff\n'
        b"#define BROKEN \\\n"
        b"  still_broken \\"
    )
    assert untouched.read_bytes() == original
    assert runner.invoke(app, [*args, "--check"]).exit_code == 0
    assert tsa.align_trailing_slashes("#define V \\\n  1\n", width=80).index("\\") == 79


@requires_repo
def test_tsa_windows_launcher_exit_code(tmp_path: Path) -> None:
    source = tmp_path / "macros.inc"
    source.write_bytes(b"#define Sum \\\n    100 + 200\n")
    result = subprocess.run(
        [sys.executable, str(ROOT / "bin/ph.py"), "dev", "tsa", "--check", str(source)],
        cwd=tmp_path,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1
    assert b"Would align" in result.stdout


def _pe(*, plus: bool, extra: int, instrumented: bool = True) -> bytearray:
    # A load configuration in .rdata pointing into a separate .gfids section.
    image = bytearray(0x600)
    image[:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, 0x80)
    image[0x80:0x84] = b"PE\0\0"
    size = 240 if plus else 224
    struct.pack_into("<HH12xH", image, 0x84, 0x8664 if plus else 0x14C, 2, size)
    opt = 0x98
    struct.pack_into("<H", image, opt, 0x20B if plus else 0x10B)
    if plus:
        base = 0x140000000
        struct.pack_into("<Q", image, opt + 24, base)
    else:
        base = 0x400000
        struct.pack_into("<I", image, opt + 28, base)
    dirs = opt + (112 if plus else 96)
    struct.pack_into("<I", image, dirs - 4, 16)
    struct.pack_into("<II", image, dirs + 80, 0x2020, 160)
    section = opt + size
    struct.pack_into("<8sIIII", image, section, b".rdata", 512, 0x2000, 512, 0x200)
    struct.pack_into("<8sIIII", image, section + 40, b".gfids", 512, 0x5000, 512, 0x400)
    struct.pack_into("<I", image, 0x220, 160)
    flags = (extra << 28) | (0x100 if instrumented else 0)
    if plus:
        struct.pack_into("<QQI", image, 0x2A0, base + 0x5040, 3, flags)
    else:
        struct.pack_into("<III", image, 0x270, base + 0x5040, 3, flags)
    for index, rva in enumerate((0x1080, 0x1020, 0x1080)):
        offset = 0x440 + index * (4 + extra)
        struct.pack_into("<I", image, offset, rva)
        image[offset + 4 : offset + 4 + extra] = b"\xff" * extra
    return image


@pytest.mark.parametrize(("plus", "extra"), [(False, 0), (True, 1), (False, 15)])
def test_cfg_dump_formats(tmp_path: Path, plus: bool, extra: int) -> None:
    path = tmp_path / "example.dll"
    path.write_bytes(_pe(plus=plus, extra=extra))
    args = ["dev", "cfg-rvas", "dump", str(path), "--format"]
    result = runner.invoke(app, [*args, "json"])
    assert result.exit_code == 0
    metadata = json.loads(result.stdout)
    assert metadata["pe_format"] == ("PE32+" if plus else "PE32")
    assert metadata["entry_stride"] == 4 + extra
    assert metadata["raw_count"] == 3 and metadata["count"] == 2
    assert metadata["min_rva"] == 0x1020 and metadata["max_rva"] == 0x1080
    assert metadata["rvas"] == [0x1020, 0x1080]
    assert runner.invoke(app, [*args, "hex"]).stdout == "0x00001020\n0x00001080\n"
    assert runner.invoke(app, [*args, "dec"]).stdout == "4128\n4224\n"
    keys = struct.pack("<II", 0x1020, 0x1080)
    assert runner.invoke(app, [*args, "keys"]).stdout_bytes == keys
    out = tmp_path / "example-2.keys"
    assert runner.invoke(app, [*args, "keys", "--out", str(out)]).exit_code == 0
    assert out.read_bytes() == keys


@pytest.mark.parametrize(
    "offset", [0, 0x3C, 0x80, 0x86, 0x94, 0x98, 0x98 + 28, 0x270, 0x274]
)
def test_cfg_reject_invalid_pe_offsets_and_sizes(offset: int) -> None:
    image = _pe(plus=False, extra=1)
    struct.pack_into("<I", image, offset, 0xFFFFFFFF)
    with pytest.raises(ValueError):
        cfg_rvas.parse_guard_table(bytes(image))


def test_cfg_scan_skips_non_images_and_keeps_colliding_names(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    output = tmp_path / "keys"
    (nested / "table.EXE").write_bytes(_pe(plus=True, extra=3))
    (tmp_path / "table.dll").write_bytes(_pe(plus=False, extra=2))
    (tmp_path / "ignored.txt").write_bytes(b"")
    (nested / "bad.sys").write_bytes(b"MZ")
    (nested / "unused.sys").write_bytes(_pe(plus=True, extra=0, instrumented=False))
    result = runner.invoke(
        app, ["dev", "cfg-rvas", "scan", str(tmp_path), "--output-dir", str(output)]
    )
    assert result.exit_code == 0
    assert json.loads(result.stdout) == {
        "scanned": 4,
        "written": 2,
        "skipped": 2,
        "invalid": 1,
        "non_cf": 1,
    }
    assert (output / "table-2.keys").is_file()
    assert len(list(output.glob("*.keys"))) == 2


@requires_repo
def test_legacy_public_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    messages = importlib.import_module("generate_message_table")
    assert messages.write_source is codegen.write_source
    assert messages.write_header is codegen.write_header
    assert (
        importlib.import_module("generate_rawdog_jit_header").emit_array
        is codegen.emit_array
    )
    assert (
        importlib.import_module("build_wasm").build_wasm_assets
        is wasm_build.build_wasm_assets
    )
    assert importlib.import_module("check-package-notices").verify is notices.verify


def _script(cwd: Path, name: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, "-I", "-S", str(ROOT / "scripts" / name), *args],
        check=True,
        cwd=cwd,
        capture_output=True,
    )


@requires_repo
def test_codegen_shims_match_cli_without_site_packages(tmp_path: Path) -> None:
    blob = tmp_path / "blob.bin"
    blob.write_bytes(bytes(range(16)))
    source = tmp_path / "messages.c"
    header = source.with_suffix(".h")
    _script(
        tmp_path,
        "generate_message_table.py",
        "--input",
        blob.name,
        "--output-c",
        source.name,
        "--output-h",
        header.name,
    )
    out = tmp_path / "ph"
    result = runner.invoke(
        app, ["dev", "gen-message-table", str(blob), str(out / source.name)]
    )
    assert result.exit_code == 0
    assert "PerfectHashErrorsEnglishBinSize = 16u;" in source.read_text()
    assert source.read_bytes() == (out / source.name).read_bytes()
    assert header.read_bytes() == (out / header.name).read_bytes()
    _script(
        tmp_path,
        "generate_rawdog_jit_header.py",
        "--input",
        blob.name,
        "--output",
        "raw.h",
        "--symbol",
        "TestBlob",
    )
    result = runner.invoke(
        app,
        [
            "dev",
            "gen-rawdog-header",
            str(blob),
            str(out / "raw.h"),
            "--symbol",
            "TestBlob",
        ],
    )
    assert result.exit_code == 0
    assert "static const unsigned char TestBlob[]" in (out / "raw.h").read_text()
    assert (tmp_path / "raw.h").read_bytes() == (out / "raw.h").read_bytes()


@requires_repo
def test_notice_and_wasm_shims(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wheel = tmp_path / "sample.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in notices.NOTICES:
            archive.write(ROOT / name, f"sample.dist-info/licenses/{name}")
    _script(tmp_path, "check-package-notices.py", ".")
    assert runner.invoke(app, ["dev", "check-notices", str(wheel)]).exit_code == 0
    with zipfile.ZipFile(wheel, "w"):
        pass
    assert runner.invoke(app, ["dev", "check-notices", str(tmp_path)]).exit_code != 0

    wheel.write_bytes(b"not a wheel")
    result = runner.invoke(app, ["dev", "check-notices", str(wheel)])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)

    _script(tmp_path, "build_wasm.py", "--help")

    def fake_build(out_dir: Path, *, verify: bool) -> Path:
        assert out_dir == tmp_path and verify
        return out_dir

    monkeypatch.setattr(wasm_build, "build_wasm_assets", fake_build)
    result = runner.invoke(app, ["dev", "build-wasm", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0
    assert str(tmp_path) in result.stdout
