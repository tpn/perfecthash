# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Developer commands for source trees, key sets and build artifacts."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal

import typer

from .._repo import _is_repo_root, resolve_repo_root
from . import cfg_rvas, codegen, lint, notices, raw_cstrings, tsa, wasm_build

app = typer.Typer(no_args_is_help=True, help=__doc__)
cfg_app = typer.Typer(no_args_is_help=True, help=cfg_rvas.__doc__)
app.add_typer(cfg_app, name="cfg-rvas")

InputFile = Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)]
OutputFormatOption = Annotated[Literal["text", "json"], typer.Option("--format")]


@contextmanager
def _handle_errors() -> Iterator[None]:
    try:
        yield
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc


def _echo_lint_report(report: lint.LintReport, output_format: str) -> None:
    if output_format == "json":
        typer.echo(json.dumps(report.to_dict()))
        return
    if not report.checks:
        typer.echo("No staged files to check.")
        return
    for item in report.checks:
        prefix = "PASS" if item.ok else "FAIL"
        typer.echo(f"[{prefix}] {item.name}: {item.summary}")
        for detail in item.details:
            typer.echo(f"  {detail}")
    if any(not item.ok and item.name != "cnf" for item in report.checks):
        typer.echo(
            "Hint: run `uv run ph dev lint --fix` to auto-format and sync headers.",
            err=True,
        )


@app.command("tsa")
def align(
    paths: Annotated[
        list[Path] | None,
        typer.Argument(
            exists=True,
            help="Files or directories to align (defaults to the repository root).",
        ),
    ] = None,
    width: Annotated[
        int | None,
        typer.Option(
            min=2,
            help=(
                "Minimum 1-based backslash column (defaults to tight per-macro "
                "alignment one space past each macro's longest line)."
            ),
        ),
    ] = None,
    check: Annotated[
        bool, typer.Option(help="Report drift without writing files.")
    ] = False,
    output_format: OutputFormatOption = "text",
) -> None:
    """Align multiline #define continuations in C/C++ and CUDA files or trees."""
    with _handle_errors():
        if paths:
            targets = paths
        else:
            repo = resolve_repo_root()
            if not _is_repo_root(repo):
                raise ValueError(
                    "Pass explicit PATHS when running `ph dev tsa` "
                    "outside a PerfectHash checkout"
                )
            targets = [repo]
        checked, changed = tsa.align_files(targets, width=width, check=check)
    if output_format == "json":
        typer.echo(
            json.dumps({"checked": checked, "changed": [str(p) for p in changed]})
        )
    else:
        for path in changed:
            typer.echo(f"{'Would align' if check else 'Aligned'} {path}")
    if check and changed:
        raise typer.Exit(1)


@app.command("raw-c-strings")
def sync_raw_c_strings_command(
    check: Annotated[
        bool,
        typer.Option(
            help="Verify *_RawCString.h headers match their source templates."
        ),
    ] = False,
    root: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            file_okay=False,
            help="Repository checkout root (auto-detected by default).",
        ),
    ] = None,
    output_format: OutputFormatOption = "text",
) -> None:
    """Regenerate or check embedded src/PerfectHash/*_RawCString.h headers."""
    with _handle_errors():
        checked, changed = raw_cstrings.sync_raw_cstrings(root, check=check)
    if output_format == "json":
        typer.echo(
            json.dumps({"checked": checked, "changed": [str(p) for p in changed]})
        )
    else:
        for path in changed:
            typer.echo(f"{'Would update' if check else 'Updated'} {path}")
    if check and changed:
        raise typer.Exit(1)


@app.command("cnf")
def cnf_command(
    paths: Annotated[
        list[Path] | None,
        typer.Argument(
            exists=True, help="Strictly audit these C files or directories."
        ),
    ] = None,
) -> None:
    """Check Cutler Normal Form (defaults to the repository policy)."""
    with _handle_errors():
        result = lint.run_cnf(paths)
    for detail in result.details:
        typer.echo(detail)
    typer.echo(result.summary)
    if not result.ok:
        raise typer.Exit(1)


@app.command("lint")
def lint_command(
    paths: Annotated[
        list[Path] | None,
        typer.Argument(
            exists=True,
            help="Optional subset of files or directories (defaults to full checkout).",
        ),
    ] = None,
    staged: Annotated[
        bool,
        typer.Option("--staged", help="Check only files staged in the Git index."),
    ] = False,
    fix: Annotated[
        bool,
        typer.Option(
            "--fix",
            help="Apply tsa, RawCString sync, ruff --fix, black and cargo fmt fixes.",
        ),
    ] = False,
    output_format: OutputFormatOption = "text",
) -> None:
    """Run fast source style, formatting, RawCString and hygiene checks."""
    with _handle_errors():
        report = lint.run_lint(paths=paths, staged=staged, fix=fix)
    _echo_lint_report(report, output_format)
    if not report.ok:
        raise typer.Exit(1)


@app.command("pre-commit")
def pre_commit_command(
    all_files: Annotated[
        bool,
        typer.Option(
            "--all-files",
            help="Check the entire repository instead of only staged files.",
        ),
    ] = False,
    output_format: OutputFormatOption = "text",
) -> None:
    """Run staged pre-commit checks invoked by Git hooks."""
    with _handle_errors():
        report = lint.run_lint(staged=not all_files)
    _echo_lint_report(report, output_format)
    if not report.ok:
        raise typer.Exit(1)


@app.command("install-hooks")
def install_hooks_command(
    check: Annotated[
        bool,
        typer.Option("--check", help="Verify local Git pre-commit hook installation."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force", help="Overwrite an existing custom .git/hooks/pre-commit file."
        ),
    ] = False,
    output_format: OutputFormatOption = "text",
) -> None:
    """Install local Git pre-commit hooks for this checkout and its worktrees."""
    with _handle_errors():
        info = lint.install_hooks(check=check, force=force)
    if output_format == "json":
        typer.echo(json.dumps(info))
    elif check:
        state = "configured" if info["configured"] else "not configured"
        typer.echo(
            f"Git hooks {state} (core.hooksPath={info['hooks_path']}, "
            f"common_hook={info['common_hook']})"
        )
    else:
        typer.echo(
            f"Installed Git hooks: core.hooksPath={info['hooks_path']} "
            f"({info['tracked_hook']}, fallback {info['common_hook']})"
        )
    if check and not info["configured"]:
        raise typer.Exit(1)


@cfg_app.command("dump")
def dump(
    pe_path: InputFile,
    output_format: Annotated[cfg_rvas.OutputFormat, typer.Option("--format")] = "hex",
    out: Annotated[Path | None, typer.Option(dir_okay=False)] = None,
) -> None:
    """Extract sorted, unique GuardCF RVAs from one PE32 or PE32+ image."""
    with _handle_errors():
        data = cfg_rvas.parse_guard_table(pe_path.read_bytes()).encode(output_format)
        if out is None:
            sys.stdout.buffer.write(data)
        else:
            if out.exists() and out.samefile(pe_path):
                raise ValueError("Output would overwrite the input image")
            out.write_bytes(data)


@cfg_app.command("scan")
def scan(
    input_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    output_dir: Annotated[Path, typer.Option(file_okay=False)],
) -> None:
    """Recursively convert .dll, .exe and .sys images into .keys files."""
    with _handle_errors():
        typer.echo(json.dumps(cfg_rvas.scan(input_dir, output_dir)))


@app.command("check-notices")
def check_notices(
    dist_paths: Annotated[list[Path], typer.Argument(exists=True)],
    conda: Annotated[bool, typer.Option(help="Inspect only conda archives.")] = False,
) -> None:
    """Verify license and third-party notices in archives or distribution trees."""
    with _handle_errors():
        notices.check_notices(dist_paths, conda=conda)


@app.command("build-wasm")
def build_wasm(
    output_dir: Annotated[
        Path, typer.Option("--output-dir", "--output")
    ] = wasm_build.DEFAULT_OUT_DIR,
    skip_verify: bool = False,
) -> None:
    """Build WASM modules, AOT fixtures and JS assets, then check parity."""
    with _handle_errors():
        result = wasm_build.build_wasm_assets(output_dir, verify=not skip_verify)
        typer.echo(f"Built PerfectHash WASM assets at {result}")


@app.command("gen-message-table")
def gen_message_table(
    input_dbg: InputFile,
    output_c: Path,
    output_h: Annotated[
        Path | None, typer.Option(help="Defaults to OUTPUT_C with .h suffix.")
    ] = None,
    symbol: str = codegen.MESSAGE_SYMBOL,
) -> None:
    """Embed a binary message table in a C source file and companion header."""
    with _handle_errors():
        codegen.generate_message_table(
            input_dbg, output_c, output_h or output_c.with_suffix(".h"), symbol
        )


@app.command("gen-rawdog-header")
def gen_rawdog_header(
    input_bin: InputFile,
    output_h: Path,
    symbol: Annotated[str, typer.Option()],
) -> None:
    """Embed a RawDog JIT byte blob in a C header."""
    with _handle_errors():
        codegen.generate_rawdog_header(input_bin, output_h, symbol)
