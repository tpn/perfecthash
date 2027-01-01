# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Exercise developer commands and the standalone, system-Python build entry points."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from perfecthash.dev import (
    cfg_rvas,
    codegen,
    lint,
    notices,
    raw_cstrings,
    tsa,
    wasm_build,
)

ROOT = Path(__file__).resolve().parents[2]
requires_repo = pytest.mark.skipif(
    not (ROOT / "scripts").is_dir(), reason="Requires the build scripts in a checkout"
)
runner = CliRunner()


def test_tsa_blocks_check_and_round_trip(app: typer.Typer, tmp_path: Path) -> None:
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
def test_tsa_module_cli_exit_code(tmp_path: Path) -> None:
    source = tmp_path / "macros.inc"
    source.write_bytes(b"#define Sum \\\n    100 + 200\n")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "perfecthash",
            "dev",
            "tsa",
            "--check",
            str(source),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "python")},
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
def test_cfg_dump_formats(
    app: typer.Typer, tmp_path: Path, plus: bool, extra: int
) -> None:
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


def test_cfg_scan_skips_non_images_and_keeps_colliding_names(
    app: typer.Typer, tmp_path: Path
) -> None:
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


def _standalone(cwd: Path, rel_module_path: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, "-I", "-S", str(ROOT / rel_module_path), *args],
        check=True,
        cwd=cwd,
        capture_output=True,
    )


def _module(cwd: Path, module_name: str, *args: str) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import runpy, sys; "
                "sys.modules['pydantic'] = None; "
                "sys.modules['typer'] = None; "
                f"sys.argv = [{module_name!r}, *sys.argv[1:]]; "
                f"runpy.run_module({module_name!r}, run_name='__main__')"
            ),
            *args,
        ],
        check=True,
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(ROOT / "python")},
        capture_output=True,
    )


@requires_repo
def test_standalone_dev_modules_without_third_party_deps() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "sys.modules['pydantic'] = None; "
                "sys.modules['typer'] = None; "
                "import perfecthash; "
                "from perfecthash.dev import codegen, notices, wasm_build; "
                "assert isinstance(perfecthash.__version__, str); "
                "assert set(perfecthash._EXPORT_MODULES) | {'__version__'} "
                "== set(perfecthash.__all__); "
                "assert callable(codegen.write_source); "
                "assert callable(codegen.emit_array); "
                "assert callable(wasm_build.build_wasm_assets); "
                "assert callable(notices.verify)"
            ),
        ],
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "python")},
        capture_output=True,
    )


@requires_repo
def test_codegen_standalone_matches_cli_without_site_packages(
    app: typer.Typer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The actual checkout may be read-only. Give the isolated script, module
    # subprocess and in-process CLI the same temporary checkout.
    script = Path("python/perfecthash/dev/codegen.py")
    generator = tmp_path / script
    generator.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / script, generator)
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "LICENSE").touch()
    (tmp_path / "include/PerfectHash").mkdir(parents=True)
    monkeypatch.setenv("PERFECTHASH_REPO_ROOT", str(tmp_path))
    monkeypatch.setattr(codegen, "REPO_ROOT", tmp_path)

    blob = tmp_path / "blob.bin"
    blob.write_bytes(bytes(range(16)))
    source = tmp_path / "messages.c"
    header = source.with_suffix(".h")
    _standalone(
        tmp_path,
        str(generator),
        "gen-message-table",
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
    _standalone(
        tmp_path,
        str(generator),
        "gen-rawdog-header",
        "--input",
        blob.name,
        "--output",
        "raw.h",
        "--symbol",
        "TestBlob",
    )
    _module(
        tmp_path,
        "perfecthash.dev.codegen",
        "gen-rawdog-header",
        "--input",
        blob.name,
        "--output",
        "raw_mod.h",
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
    assert (tmp_path / "raw_mod.h").read_bytes() == (out / "raw.h").read_bytes()


def test_codegen_rejects_paths_outside_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(codegen, "REPO_ROOT", root)
    blob = root / "blob.bin"
    blob.write_bytes(b"data")
    outside = root / ".." / "repo-other.bin"
    outside.write_bytes(b"keep")
    with pytest.raises(ValueError, match="outside the repository"):
        codegen.generate_rawdog_header(outside, root / "raw.h", "Blob")
    with pytest.raises(ValueError, match="outside the repository"):
        codegen.generate_message_table(blob, root / "message.c", outside)
    assert outside.read_bytes() == b"keep"
    assert not (root / "message.c").exists()
    assert not (root / "raw.h").exists()


@requires_repo
def test_notice_and_wasm_standalone_entrypoints(
    app: typer.Typer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / "sample.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in notices.NOTICES:
            archive.write(ROOT / name, f"sample.dist-info/licenses/{name}")
    _standalone(tmp_path, "python/perfecthash/dev/notices.py", ".")
    _module(tmp_path, "perfecthash.dev.notices", ".")
    assert runner.invoke(app, ["dev", "check-notices", str(wheel)]).exit_code == 0
    with zipfile.ZipFile(wheel, "w"):
        pass
    assert runner.invoke(app, ["dev", "check-notices", str(tmp_path)]).exit_code != 0

    wheel.write_bytes(b"not a wheel")
    result = runner.invoke(app, ["dev", "check-notices", str(wheel)])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)

    _standalone(tmp_path, "python/perfecthash/dev/wasm_build.py", "--help")

    def fake_build(out_dir: Path, *, verify: bool) -> Path:
        assert out_dir == tmp_path and verify
        return out_dir

    monkeypatch.setattr(wasm_build, "build_wasm_assets", fake_build)
    result = runner.invoke(app, ["dev", "build-wasm", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0
    assert str(tmp_path) in result.stdout


def test_tsa_prunes_build_worktrees_and_vendored_sqlite(tmp_path: Path) -> None:
    (tmp_path / "CMakePresets.json").write_text("{}", encoding="utf-8")
    good = tmp_path / "src" / "good.h"
    good.parent.mkdir(parents=True)
    good.write_text("#define M \\\n    100 + 200\n", encoding="utf-8")

    for skipped in (
        tmp_path / "build-debug" / "gen.h",
        tmp_path / ".worktrees" / "wt" / "wt.h",
        tmp_path / "examples" / "sqlite-online-jit" / "sqlite" / "sqlite3.c",
    ):
        skipped.parent.mkdir(parents=True, exist_ok=True)
        skipped.write_text("#define UNALIGNED   \\\n  1\n", encoding="utf-8")

    checked, changed = tsa.align_files([tmp_path], check=True)
    assert checked == 1
    assert changed == [good]


def test_raw_cstrings_round_trip_and_orphan_detection(
    app: typer.Typer, tmp_path: Path
) -> None:
    comp = tmp_path / "src" / "CompiledPerfectHashTable"
    raw_dir = tmp_path / "src" / "PerfectHash"
    inc = tmp_path / "include" / "PerfectHash"
    comp.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    inc.mkdir(parents=True)

    (comp / "Makefile").write_text("all:\n\t@true\n", encoding="utf-8")
    (comp / "Sample.c").write_text('#define A \\\n    "hello"\n', encoding="utf-8")
    (inc / "CompiledPerfectHash.props.in").write_text("<Project />\n", encoding="utf-8")
    (inc / "no_sal2.h").write_text("#define _In_\n", encoding="utf-8")
    (inc / "CompiledPerfectHash.h").write_text("typedef int X;\n", encoding="utf-8")
    (inc / "CompiledPerfectHashMacroGlue.h").write_text(
        "#define GLUE(U) U\n", encoding="utf-8"
    )

    check_fail = runner.invoke(
        app, ["dev", "raw-c-strings", "--check", "--root", str(tmp_path)]
    )
    assert check_fail.exit_code == 1

    sync_ok = runner.invoke(app, ["dev", "raw-c-strings", "--root", str(tmp_path)])
    assert sync_ok.exit_code == 0
    sample_raw = (raw_dir / "Sample_CSource_RawCString.h").read_text(encoding="utf-8")
    assert "// Begin Sample.c.\\n" in sample_raw
    assert '\\\\\\n"' in sample_raw
    assert '\\"hello\\"\\n"' in sample_raw

    check_ok = runner.invoke(
        app, ["dev", "raw-c-strings", "--check", "--root", str(tmp_path)]
    )
    assert check_ok.exit_code == 0

    (raw_dir / "Orphan_CSource_RawCString.h").write_text("// stale\n", encoding="utf-8")
    orphan = runner.invoke(
        app, ["dev", "raw-c-strings", "--check", "--root", str(tmp_path)]
    )
    assert orphan.exit_code == 2
    assert "Orphaned RawCString header" in orphan.stderr


@requires_repo
def test_repo_filework_order_and_raw_cstrings_clean() -> None:
    fw_text = (ROOT / "src/PerfectHash/PerfectHashFileWork.h").read_text(
        encoding="utf-8"
    )
    assert lint.check_filework_order(fw_text) == []
    broken_stream = fw_text.replace(
        "&TableFileExtension,",
        "&CHeaderFileExtension,",
        1,
    )
    assert any(
        "Stream entry" in err for err in lint.check_filework_order(broken_stream)
    )

    broken_contig = fw_text.replace("VCProjectTestExeFile,", "PythonFile,", 1)
    assert any(
        "VERB_VCPROJECT_FILE_WORK_TABLE" in err
        for err in lint.check_filework_order(broken_contig)
    )

    checked, changed = raw_cstrings.sync_raw_cstrings(ROOT, check=True)
    assert checked == 25 and changed == []


def test_lint_first_party_spdx(tmp_path: Path) -> None:
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    header = tmp_path / "example.h"
    vendored = tmp_path / "examples/sqlite-online-jit/sqlite/sqlite3.h"
    vendored.parent.mkdir(parents=True)
    tag = "SPDX-License-Identifier:"
    vendored.write_text(f"// {tag} BSD-3-Clause\n", encoding="utf-8")

    def check_rejected(report: lint.LintReport) -> None:
        assert not report.ok
        assert any(
            "example.h:2: BSD-3-Clause" in detail
            for item in report.checks
            for detail in item.details
        )

    for license_id in ("BSD-3-Clause", "BSD-3-Clause OR Apache-2.0"):
        header.write_text(f"/*++\n{tag} {license_id}\n--*/\n", encoding="utf-8")
        check_rejected(lint.run_lint(tmp_path, paths=[header, vendored]))

    subprocess.run(["git", "-C", str(tmp_path), "add", "example.h"], check=True)
    header.write_text(
        f'// {tag} Apache-2.0\nconst char *example = "{tag} BSD-3-Clause";\n',
        encoding="utf-8",
    )
    assert lint.run_lint(tmp_path, paths=[header, vendored]).ok
    check_rejected(lint.run_lint(tmp_path, staged=True))


def test_precommit_staged_index_and_hook_installer(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "Test User"],
        check=True,
    )

    (repo / ".githooks").mkdir()
    (repo / ".githooks" / "pre-commit").write_text(
        "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
    )
    info = lint.install_hooks(repo)
    assert info["configured"] is True
    assert lint.install_hooks(repo, check=True)["configured"] is True

    header = repo / "src" / "macro.h"
    header.parent.mkdir(parents=True)
    banner = "/*++\nModule Name: macro.h\nAbstract: Test macro alignment.\n--*/\n"
    macro = banner + "#define BAD \\\n    1000 + 2000\n"
    header.write_text(macro, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "src/macro.h"], check=True)

    failed = lint.run_lint(repo, staged=True)
    assert not failed.ok
    assert any(item.name == "tsa" and not item.ok for item in failed.checks)

    fixed = lint.run_lint(repo, fix=True)
    assert fixed.ok
    # Index still holds the unaligned version until re-staged.
    still_unstaged = lint.run_lint(repo, staged=True)
    assert not still_unstaged.ok

    subprocess.run(["git", "-C", str(repo), "add", "src/macro.h"], check=True)
    # Dirty the working tree with an unaligned edit while the staged index is clean.
    header.write_text(banner + "#define BAD    \\\n  1 + 2\n", encoding="utf-8")
    clean_index = lint.run_lint(repo, staged=True)
    assert clean_index.ok

    conflict = repo / "notes.txt"
    conflict.write_text("<<<<<<< HEAD\nours\n=======\ntheirs\n>>>>>>> branch\n")
    subprocess.run(["git", "-C", str(repo), "add", "notes.txt"], check=True)
    conflict_report = lint.run_lint(repo, staged=True)
    assert not conflict_report.ok
    assert any(
        item.name == "hygiene" and not item.ok for item in conflict_report.checks
    )

    # Explicit root path "." uses tracked/pruned expansion, ignoring .venv/.worktrees.
    (repo / ".venv" / "bad").mkdir(parents=True)
    (repo / ".venv" / "bad" / "unaligned.h").write_text(
        "#define BAD \\\n    1000 + 2000\n", encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(repo), "rm", "-f", "notes.txt"], check=True)
    header.write_text(tsa.align_trailing_slashes(macro), encoding="utf-8")
    dot_report = lint.run_lint(repo, paths=[repo])
    assert dot_report.ok
    with pytest.raises(ValueError, match="outside repository root"):
        lint.run_lint(repo, paths=[tmp_path])

    # Custom hook overwrite check happens before mutating core.hooksPath.
    repo2 = tmp_path / "repo2"
    repo2.mkdir()
    subprocess.run(["git", "init", str(repo2)], check=True, capture_output=True)
    (repo2 / ".githooks").mkdir()
    (repo2 / ".githooks" / "pre-commit").write_text("#!/bin/sh\n", encoding="utf-8")
    (repo2 / ".git" / "hooks" / "pre-commit").write_text(
        "#!/bin/sh\necho custom\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        lint.install_hooks(repo2)
    cfg = subprocess.run(
        ["git", "-C", str(repo2), "config", "--get", "core.hooksPath"],
        capture_output=True,
        text=True,
    )
    assert cfg.returncode != 0
