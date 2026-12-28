# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Build and check the PerfectHash guide and inventory the public APIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from .._repo import resolve_repo_root
from .site_cli import register_site_commands

GUIDE_DIR = resolve_repo_root() / "docs" / "guide"
SURFACE_NAMES = (
    "c_headers",
    "errors",
    "flags",
    "etw",
    "python",
    "wasm",
    "rust",
)

app = typer.Typer(no_args_is_help=True, help=__doc__)
register_site_commands(app)


@app.command("inventory")
def inventory_command(
    surface: Annotated[
        str, typer.Option(help="Select all or " + ", ".join(SURFACE_NAMES))
    ] = "all",
    out: Annotated[
        Path | None, typer.Option(help="JSON output file (default stdout).")
    ] = None,
) -> None:
    """Read public declarations and documentation from the source checkout."""
    from .inventory import SURFACES, inventory

    if surface != "all" and surface not in SURFACES:
        raise typer.BadParameter(
            f"Expected all or {', '.join(SURFACES)}", param_hint="--surface"
        )
    try:
        data = json.dumps(
            inventory(surface), indent=2, ensure_ascii=False, sort_keys=True
        )
        if out is None:
            typer.echo(data)
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(data + "\n", encoding="utf-8", newline="\n")
    except (OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command("check-api")
def check_api(
    guide_dir: Annotated[
        Path, typer.Option(help="Guide source directory.")
    ] = GUIDE_DIR,
    allow_missing_api_dir: Annotated[
        bool,
        typer.Option(
            "--allow-missing-api-dir/--no-allow-missing-api-dir",
            help="Warn if the api directory has yet to be created.",
        ),
    ] = True,
    strict: Annotated[
        bool, typer.Option("--strict", help="Require the api directory.")
    ] = False,
) -> None:
    """Report all undocumented public symbols in the guide's API chapters."""
    from .inventory import check_api_coverage

    api = guide_dir / "api"
    if allow_missing_api_dir and not strict and not api.exists():
        typer.echo(
            f"Warning: missing API directory {api}, skipping API coverage.", err=True
        )
        return
    try:
        missing = check_api_coverage(guide_dir)
    except (OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    if missing:
        typer.echo(f"Undocumented API symbols ({len(missing)}):", err=True)
        typer.echo("\n".join(missing), err=True)
        raise typer.Exit(1)
    typer.echo(f"Verified API coverage in {api}")
