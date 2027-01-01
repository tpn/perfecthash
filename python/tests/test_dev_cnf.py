# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Check mechanical Cutler Normal Form rules and repository policy."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from perfecthash.dev import cnf, lint, tsa

BANNER = """/*++
Module Name: Example.c
Abstract: A small example.
--*/
"""
CLEAN = BANNER + r"""
typedef const PH_FOO *PCPH_FOO;

void
Example(
    _In_ PCPH_FOO Item
    )
{
    const char *Text = "/* // const FOO * */";
    const char *Quoted = "\"// if (Bad) Fail(); {";
    char Quote = '\'';

    //
    // Neither /* nor const PH_FOO * is code here.
    //
    if (Ready(Item)) {
        do {
            Run();
        } while (Again());
    }
}
"""


def test_clean_source_and_literals() -> None:
    assert cnf.check_source(CLEAN) == []
    assert not cnf.check_source(BANNER + "typedef const PH_FOO *PCPH_FOO, **PPCPH_FOO;")
    assert cnf.check_source("\ufeff" + CLEAN.replace("\n", "\r\n")) == []
    assert cnf.check_source(BANNER + 'char *Text = "start\\\n/* // end";') == []
    for primitive in ("char", "void", "uint8_t", "uint32_t", "uint64_t", "size_t"):
        assert cnf.check_source(BANNER + f"const {primitive} *Value;") == []


@pytest.mark.parametrize(
    "text",
    [
        "",
        "int Value;\n",
        "\n" + BANNER,
        BANNER.replace("Module Name:", "Name:"),
        BANNER.replace("Abstract:", "Summary:"),
        BANNER.replace("--*/", "*/"),
    ],
)
def test_file_banner(text: str) -> None:
    assert ("file-banner", 1) in [(v.rule, v.line) for v in cnf.check_source(text)]


@pytest.mark.parametrize(
    ("source", "rule"),
    [
        ("int Value; /* inline */", "no-c-block-comments"),
        ("/* first\n   second */", "no-c-block-comments"),
        ("// unbordered", "bordered-comments"),
        ("// no top\n//", "bordered-comments"),
        ("//\n// no bottom", "bordered-comments"),
        ('Log("//"); // trailing', "bordered-comments"),
        ("int Value; //", "bordered-comments"),
        ("#endif // HEADER", "bordered-comments"),
        ("#define BAD(X /* inline */) X", "no-c-block-comments"),
        ("#if USE == 1\nint Example(void) { }\n#endif", "function-layout"),
        ("A" * 81, "line-length"),
        ("\t" + "A" * 73, "line-length"),
        ("const PH_FOO *Item;", "pc-pointer-typedef"),
        ("return (const IMAGE_32*)Address;", "pc-pointer-typedef"),
        ("const PH_FOO\n    *Item;", "pc-pointer-typedef"),
        ("if (Ready(Item)) Run();", "braced-control-flow"),
        ("#define BAD(X) if (X) Run()", "braced-control-flow"),
        ("for (I = 0; I < Count; ++I) Run();", "braced-control-flow"),
        ("while (Next()) Run();", "braced-control-flow"),
        ("int Example(void) { return 0; }", "function-layout"),
        ("#define ENTER {\nint Example(void) { return 0; }", "function-layout"),
        ('extern "C" {\nint Example(void) { return 0; }\n}', "function-layout"),
        ("if (Ready) { Run(); } else Skip();", "braced-control-flow"),
        ("typedef const FOO *WrongName;", "pc-pointer-typedef"),
        ("int\nExample(void)\n    {\n    return 0;\n    }", "function-layout"),
    ],
)
def test_violation(source: str, rule: str) -> None:
    findings = cnf.check_source(BANNER + source)
    assert [v.rule for v in findings] == [rule]
    assert findings[0].message


def test_macros_and_compound_literals_are_not_functions() -> None:
    source = r"""
#define RUN(X) do { Run(X); } while (0)
#define ENTRY(X) { X, 0 }
#define ZERO(T) (T) { 0 }
#define CHECK(X) if (X) \
    { Run(); }

int *Values = (int[]) { 1, 2 };
"""
    assert cnf.check_source(BANNER + source) == []


def test_flag_bitfield_union() -> None:
    source = BANNER + (
        "#define PH_FOO_CREATE_FLAG_BAR (1u << 0)\n"
        "#define PH_FOO_FLAG_BAZ 0x00000001\n"
        "#define PH_SCOPE_FLAG_SYNTHETIC 16u\n"
        "  # define\tA2_FLAG_3 \\\n"
        "    (1UL << 3)\n"
        "#define PH_FOO_FLAG_ALIAS SOME_OTHER_MASK\n"
    )
    expected = [
        cnf.Violation(
            line,
            "flag-bitfield-union",
            "Define flags with a typedef union bitfield instead of #define",
        )
        for line in (5, 6, 7, 8, 10)
    ]
    assert cnf.check_source(source) == expected
    assert cnf.check_source("\ufeff" + source.replace("\n", "\r\n")) == expected
    mixed = cnf.check_source("int Value;\n#define PH_FLAG_TEST 1u")
    assert [(v.line, v.rule) for v in mixed] == [
        (1, "file-banner"),
        (2, "flag-bitfield-union"),
    ]


def test_flag_macro_tokens() -> None:
    source = r"""
#define SET_FLAG_AND_RETURN_IF_EQUAL(Name) (Name)
#define PH_FLAG_TEST( \
    Name) (Name)
#define PH_FLAGS_ALL 0xff
#define PH_FLAG_Mixed 1
#define _PH_FLAG_PRIVATE 2
#define PH_FLAG_ 4
const char *Text = "\" #define PH_FLAG_TEXT 8";
const char *More = "continued \
#define PH_FLAG_MORE 16";
// continued \
#define PH_FLAG_COMMENT 32
/*
#define PH_FLAG_BLOCK 64
*/
#define PH_FLAG_REAL/**/(1u << 7)
#/**/define/**/PH_FL\
AG_SPLIT 256
// Splice only once. \\

#define PH_FLAG_NEXT 512
#define PH_FLAG_"text"
"""
    flags = [
        v for v in cnf.check_source(BANNER + source) if v.rule == "flag-bitfield-union"
    ]
    assert [v.line for v in flags] == [21, 22, 26]


def test_conditional_do_while_tails() -> None:
    source = """
do {
    Run();
#if FEATURE
} while (More());
#else
} while (Next());
#endif
"""
    assert not cnf.check_source(BANNER + source)


def test_real_code_after_literals() -> None:
    source = BANNER + 'Log("/*"); /* forbidden */\nconst FOO *Item;\n'
    assert [(v.line, v.rule) for v in cnf.check_source(source)] == [
        (5, "no-c-block-comments"),
        (6, "pc-pointer-typedef"),
    ]


def test_line_length_only_allows_necessary_macro_padding() -> None:
    assert cnf.check_source(BANNER + "A" * 80) == []
    macro = tsa.align_trailing_slashes("#define LONG \\\n" + "A" * 79 + "\n")
    assert len(macro.splitlines()[0]) == 81
    assert cnf.check_source(BANNER + macro) == []
    for line in ("#define SHORT", "Value"):
        source = BANNER + line.ljust(80) + "\\\n    1\n"
        assert [v.rule for v in cnf.check_source(source)] == ["line-length"]


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "core.hooksPath=.unused-hooks", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _commit(repo: Path) -> None:
    _git(repo, "add", ".")
    _git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "--no-gpg-sign",
        "-m",
        "Add sources",
    )


def _cnf(report: lint.LintReport) -> lint.CheckResult:
    return next(check for check in report.checks if check.name == "cnf")


def test_flag_policy_in_all_lint_modes(tmp_path: Path) -> None:
    _git(tmp_path, "init")
    legacy = "src/PerfectHash/Graph.h"
    assert not cnf.is_strict(legacy)
    targets = [
        legacy,
        "src/PerfectHash/ExtractArg.c",
        "tests/Other/Test.c",
        "include/Other/PerfectHashCompat.h",
        "sdk/Client.c",
        "install/Tool.c",
        "src/build-tools/Options.h",
    ]
    ignored = [
        "include/PerfectHash/PerfectHashCompat.h",
        "src/PerfectHash/PerfectHashCompatPrivate.h",
        "include/PerfectHash/PerfectHashErrors.h",
        "examples/Example.c",
        "src/vendor/Library.h",
        "src/Example_RawCString.h",
    ]
    for rel in targets + ignored:
        _write(tmp_path, rel, BANNER)
    _commit(tmp_path)
    assert lint.run_lint(tmp_path).ok
    for rel in targets + ignored:
        # A missing banner on a legacy file must still be tolerated.
        prefix = "" if rel == legacy else BANNER
        _write(tmp_path, rel, prefix + "#define PH_FLAG_BAD 16u\n")
    _git(tmp_path, "add", ".")
    full = lint.run_lint(tmp_path)
    paths = lint.run_lint(tmp_path, paths=[tmp_path])
    for rel in targets:
        _write(tmp_path, rel, CLEAN)
    assert lint.run_lint(tmp_path).ok
    for report in (full, paths, lint.run_lint(tmp_path, staged=True)):
        assert not report.ok
        assert len(_cnf(report).details) == len(targets)
        assert {d.split(":")[0] for d in _cnf(report).details} == set(targets)
        assert all("[flag-bitfield-union]" in d for d in _cnf(report).details)


def test_pre_commit_reads_new_sources_from_index(tmp_path: Path) -> None:
    _git(tmp_path, "init")
    paths = ["include/Nested/New.h", "src/Other/New.c", "src/PerfectHash/Graph.h"]
    for rel in paths:
        _write(tmp_path, rel, "int Value;\n")
    _git(tmp_path, "add", ".")
    for rel in paths:
        _write(tmp_path, rel, CLEAN)
    staged = lint.run_lint(tmp_path, staged=True)
    assert not staged.ok and not _cnf(staged).ok
    for rel in paths:
        assert any(
            detail.startswith(f"{rel}:1: [file-banner] ")
            for detail in _cnf(staged).details
        )
    assert lint.run_lint(tmp_path).ok

    _git(tmp_path, "add", ".")
    for rel in paths:
        _write(tmp_path, rel, "int Value;\n")
    assert lint.run_lint(tmp_path, staged=True).ok
    assert not _cnf(lint.run_lint(tmp_path, paths=[tmp_path])).ok


def test_policy_in_shallow_checkout(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    legacy = "src/PerfectHash/PerfectHashTable.h"
    _write(repo, legacy, "int Value;\n")
    _commit(repo)
    targets = [
        "include/PerfectHash/PhTelemetry.h",
        "src/PhTelemetry/Subdir/Private.h",
        "tests/PhTelemetry/Check.c",
        "src/NewModule/New.c",
        "src/examples/New.h",
        "src/target/Platform.h",
        "include/PerfectHash/PhString.h",
    ]
    for rel in targets:
        _write(repo, rel, "int Value;\n")
    _commit(repo)
    clone = tmp_path / "shallow"
    _git(tmp_path, "clone", "--no-local", "--depth=1", str(repo), str(clone))
    assert (clone / ".git" / "shallow").is_file()
    for report in (lint.run_lint(clone), lint.run_lint(clone, paths=[clone])):
        assert not report.ok
        assert {detail.split(":")[0] for detail in _cnf(report).details} == set(targets)
    for rel in targets:
        _write(clone, rel, CLEAN)
    clean = lint.run_lint(clone)
    assert clean.ok and _cnf(clean).ok
    _write(clone, legacy, "int Edited;\n")
    _git(clone, "add", ".")
    assert lint.run_lint(clone, staged=True).ok
    for rel in targets:
        _write(clone, rel, "int Edited;\n")
    _git(clone, "add", ".")
    edited = _cnf(lint.run_lint(clone, staged=True))
    assert {detail.split(":")[0] for detail in edited.details} == set(targets)


def test_cnf_cli_policy_and_explicit_audit(
    app: typer.Typer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, "pyproject.toml", "")
    _write(tmp_path, "LICENSE", "")
    _write(tmp_path, "include/PerfectHash/PhTelemetry.h", CLEAN)
    legacy = _write(tmp_path, "src/PerfectHash/PerfectHashTable.h", "int Value;\n")
    monkeypatch.setenv("PERFECTHASH_REPO_ROOT", str(tmp_path))
    runner = CliRunner()
    args = ["dev", "cnf"]
    assert runner.invoke(app, args).exit_code == 0
    for target in (legacy, legacy.parent):
        result = runner.invoke(app, [*args, str(target)])
        assert result.exit_code == 1
        assert "PerfectHashTable.h:1: [file-banner] " in result.stdout
    legacy.write_text(CLEAN, encoding="utf-8")
    for rel in (
        "src/PerfectHash/Example_RawCString.h",
        "include/PerfectHash/PerfectHashEvents.h",
        "examples/sqlite-online-jit/sqlite/sqlite3.c",
        "examples/Example.cpp",
        "src/third_party/Library/File.h",
    ):
        _write(tmp_path, rel, "int Value;\n")
    assert runner.invoke(app, [*args, str(tmp_path)]).exit_code == 0
    _write(tmp_path, "src/PhTelemetry/Private.c", "int Value;\n")
    assert runner.invoke(app, args).exit_code == 1


def test_checkout_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[2]
    if not (root / "src/PhTelemetry").is_dir():
        pytest.skip("Requires a full source checkout")
    monkeypatch.setenv("PERFECTHASH_REPO_ROOT", str(root))
    result = lint.run_cnf()
    assert result.ok, result.details
    # A conversion or deletion should retire its exception, even in a
    # shallow checkout. Otherwise a future addition at that path could slip by.
    for rel in sorted(cnf._LEGACY):
        path = root / rel
        assert path.is_file(), f"Remove deleted file {rel} from the CNF legacy list"
        text = path.read_bytes().decode("utf-8", errors="replace")
        assert cnf.check_source(
            text, check_flags=False
        ), f"Remove clean file {rel} from the CNF legacy list"


def test_routine_banner_and_iteration_macro() -> None:
    source = r"""
#define FOR_EACH_KEY \
    for (Index = 0; Index < Count; Index++)

ULONG
Example(
    _In_ ULONG Count
    )
/*++
Routine Description:
    Count keys.
Arguments:
    Count - Supplies the number of keys.
Return Value:
    The number of keys.
--*/
{
    ULONG Index;

    FOR_EACH_KEY {
        Visit(Index);
    }
    return Count;
}
"""
    assert not cnf.check_source(BANNER + source)
    declaration = source.replace("    )\n/*++", "    );\n/*++")
    assert not cnf.check_source(BANNER + declaration)
    misplaced = source.replace("    )\n/*++", "    );\nint Unrelated;\n/*++")
    assert [v.rule for v in cnf.check_source(BANNER + misplaced)] == [
        "no-c-block-comments"
    ]
    bad = source.replace("Return Value:", "Other:")
    assert [v.rule for v in cnf.check_source(BANNER + bad)] == ["no-c-block-comments"]


@pytest.mark.parametrize("body", [";", "\n    Next();"])
def test_standalone_while_after_block(body: str) -> None:
    source = BANNER + "if (Ready) { Run(); }\nwhile (More())" + body
    assert [v.rule for v in cnf.check_source(source)] == ["braced-control-flow"]


def test_target_source_directory_without_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, "pyproject.toml", "")
    _write(tmp_path, "LICENSE", "")
    _write(tmp_path, "include/PerfectHash/PhTelemetry.h", CLEAN)
    monkeypatch.setenv("PERFECTHASH_REPO_ROOT", str(tmp_path))
    _write(tmp_path, "src/target/Platform.h", "int Bad;\n")
    _write(tmp_path, "src/build-debug/CMakeFiles/CompilerIdC.c", "int Probe;\n")
    _write(tmp_path, "src/.venv/include/Library.h", "int Library;\n")
    _write(
        tmp_path,
        "build/_deps/googletest-src/include/gtest/internal/gtest-port.h",
        '#define GTEST_FLAG_PREFIX_ "gtest_"\n',
    )
    for prefix in (
        "install",
        ".perfecthash-prefix",
        "sdk",
        "build/install",
        "build/prefix",
        "build/python-prefix",
        "build-cpu/python-prefix",
        "out/release/example/full/linux/install",
    ):
        _write(
            tmp_path,
            f"{prefix}/include/PerfectHash/PerfectHashCompat.h",
            "#define FILE_FLAG_BACKUP_SEMANTICS 0x02000000\n",
        )
    monkeypatch.setenv("PATH", "")
    for result in (lint.run_cnf(), lint.run_cnf([tmp_path / "src"])):
        assert not result.ok
        assert len(result.details) == 1
        assert result.details[0].startswith("src/target/Platform.h:1: [file-banner]")


def test_external_audit_ignores_ancestor_names(tmp_path: Path) -> None:
    target = _write(tmp_path, "vendor/checkout/Example.c", "int Value;\n")
    for path in (target, target.parent):
        result = lint.run_cnf([path])
        assert not result.ok
        assert "Example.c:1: [file-banner]" in result.details[0]


def test_overlapping_external_audits(tmp_path: Path) -> None:
    example = _write(tmp_path, "examples/Example.c", "int Value;\n")
    compat = _write(
        tmp_path,
        "include/PerfectHash/PerfectHashCompat.h",
        BANNER + "#define OS_FLAG_X 1",
    )
    targets = [tmp_path, example, compat]
    result = lint.run_cnf(targets)
    assert result == lint.run_cnf(targets[::-1])
    assert len(result.details) == 1
    assert "Example.c:1: [file-banner]" in result.details[0]


def test_shared_do_close_before_alternative_tails() -> None:
    source = """
do { Run(); }
#if FEATURE
while (More());
#else
while (Next());
#endif
"""
    assert cnf.check_source(BANNER + source) == []


@pytest.mark.parametrize("nested", [False, True])
def test_other_checkout_exclusions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: bool
) -> None:
    if nested:
        _write(tmp_path, "pyproject.toml", "")
        _write(tmp_path, "LICENSE", "")
        _write(tmp_path, "include/PerfectHash/Example.h", CLEAN)
        monkeypatch.setenv("PERFECTHASH_REPO_ROOT", str(tmp_path))
    root = tmp_path / "vendor" / "other"
    _write(root, "pyproject.toml", "")
    _write(root, "LICENSE", "")
    _write(root, "include/PerfectHash/PerfectHashEvents.h", "generated")
    _write(root, "include/PerfectHash/debugbreak.h", "vendored")
    _write(
        root, "include/PerfectHash/PerfectHashCompat.h", BANNER + "#define OS_FLAG_X 1"
    )
    _write(root, "examples/sqlite-online-jit/sqlite/sqlite3.c", "vendored")
    _write(root, "src/New.h", "int Value;")
    result = lint.run_cnf([root])
    assert not result.ok
    assert len(result.details) == 1
    assert "src/New.h:1: [file-banner]" in result.details[0]


def test_preprocessor_text_is_not_control_flow() -> None:
    source = """
#error Please do not include this header directly.
#pragma message("/* //")
if (Ready) { Run(); } else
#ifdef FEATURE
{ Next(); }
#else
{ Stop(); }
#endif
"""
    assert not cnf.check_source(BANNER + source)
