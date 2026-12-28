# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Drive Clang value profiling via the Linux indirect-call shim."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from perfecthash import _telemetry

from .common import command_errors


def _library(library: Path | None) -> Path:
    if sys.platform != "linux":
        raise RuntimeError("Indirect-call profiling requires Linux")
    path = library or _telemetry.find_icall_pgo_library_path()
    if path is None or not path.is_file():
        raise FileNotFoundError("Set PERFECTHASH_PREFIX or pass --library")
    path = path.resolve()
    if re.search(r"[\s:]", str(path)):
        raise ValueError("LD_PRELOAD paths cannot contain whitespace or ':'")
    return path


def icall_ldflags(
    library: Path | None = None,
    adapter: Path | None = None,
) -> None:
    """Print shell-quoted Clang link inputs for static compiler-rt."""
    with command_errors():
        shim = _library(library)
        source = adapter or _telemetry.find_icall_pgo_adapter_path()
        if source is None or not source.is_file():
            raise FileNotFoundError("Pass --adapter pointing to IcallPgoAdapter.c")
        typer.echo(
            shlex.join(
                [
                    str(source.resolve()),
                    "-Wl,--wrap=__llvm_profile_instrument_target",
                    str(shim),
                    "-Xlinker",
                    "-rpath",
                    "-Xlinker",
                    str(shim.parent),
                ]
            )
        )


def _profiles(pattern: str) -> dict[Path, int]:
    # Support Clang's default merge pool and explicit paths including %p.
    path = Path(pattern)
    name = re.sub(r"%(?:\d*m|p)", r"[0-9_]+", re.escape(path.name))
    if name == re.escape(path.name):
        return {path: path.stat().st_mtime_ns} if path.is_file() else {}
    if not path.parent.is_dir():
        return {}
    return {
        entry: entry.stat().st_mtime_ns
        for entry in path.parent.iterdir()
        if re.fullmatch(name, entry.name) and entry.is_file()
    }


def _summary(profile: Path) -> str:
    tool = os.getenv("LLVM_PROFDATA") or shutil.which("llvm-profdata")
    if not tool:
        for version in range(23, 15, -1):
            if tool := shutil.which(f"llvm-profdata-{version}"):
                break
    if not tool:
        return "set LLVM_PROFDATA for indirect-call statistics"
    report = subprocess.run(
        [tool, "show", "--ic-targets", "--all-functions", str(profile.resolve())],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        errors="replace",
    )
    sites = re.search(r"Total number of sites with values: (\d+)", report.stdout)
    if report.returncode or not sites:
        return "indirect-call statistics unavailable"
    counts = re.findall(r"^\s*\[\s*\d+,.*?,\s*(\d+)\s*\]", report.stdout, re.M)
    return (
        f"profile totals: sites={sites[1]} site-targets={len(counts)} "
        f"indirect-calls={sum(map(int, counts))}"
    )


def icall_run(
    command: Annotated[list[str], typer.Argument(help="-- PROGRAM [ARG ...]")],
    library: Path | None = None,
    env: Annotated[list[str] | None, typer.Option(help="KEY=VALUE (repeat)")] = None,
) -> None:
    """Preload the shim and report updated profile totals on stderr.

    Static compiler-rt requires linking with icall-ldflags first. Join workers
    before exit. The child defaults to LLVM_PROFILE_FILE=default_%m.profraw
    even if Clang embedded another directory. Set LLVM_PROFILE_FILE in the
    environment or with --env to select a fresh file for per-run totals.
    Statistics discovery supports literal paths and %p, %m or %Nm in the
    filename. Other Clang templates are passed through to the program.
    """
    with command_errors():
        child = os.environ.copy()
        for pair in env or ():
            key, sep, value = pair.partition("=")
            if not key or not sep:
                raise ValueError("--env requires KEY=VALUE")
            child[key] = value
        shim = _library(library)
        child["LD_PRELOAD"] = f"{shim} {child.get('LD_PRELOAD', '')}".rstrip()
        pattern = child.setdefault("LLVM_PROFILE_FILE", "default_%m.profraw")
        try:
            before = _profiles(pattern)
        except OSError as exc:
            typer.echo(f"Profile statistics unavailable: {exc}", err=True)
            before = None
        code = subprocess.run(command, env=child).returncode
    if code:
        raise typer.Exit(code if code > 0 else 128 - code)
    if before is None:
        return
    try:
        changed = _profiles(pattern).items() - before.items()
        if not changed:
            typer.echo(f"No updated profile found for {pattern}", err=True)
        for path, _ in sorted(changed):
            typer.echo(f"{path}: {_summary(path)}", err=True)
    except OSError as exc:
        typer.echo(f"Profile statistics unavailable: {exc}", err=True)


def register(app: typer.Typer) -> None:
    app.command("icall-ldflags")(icall_ldflags)
    app.command("icall-run")(icall_run)
