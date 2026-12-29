# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0
"""Typer commands for the Quarto website and research assets."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer

from .._repo import resolve_repo_root

DEFAULT_OUTPUT = resolve_repo_root() / "docs" / "guide" / "_site"
DEFAULT_SITE_URL = "https://perfecthash.trent.me"
DEFAULT_CNAME = "perfecthash.trent.me"

Output = Annotated[
    Path, typer.Option("--output", "--site-dir", help="Rendered site directory.")
]


@contextmanager
def _report_errors() -> Iterator[None]:
    try:
        yield
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc


def register_site_commands(app: typer.Typer) -> None:
    @app.command("build")
    def build(
        output: Output = DEFAULT_OUTPUT,
        site_url: Annotated[
            str, typer.Option(help="Canonical URL for guide and LLM links.")
        ] = DEFAULT_SITE_URL,
        cname: Annotated[
            str, typer.Option(help="Custom domain. Pass an empty string to omit.")
        ] = DEFAULT_CNAME,
    ) -> None:
        """Sync assets, render the Quarto guide and check the resulting site."""
        from . import site

        with _report_errors():
            site.build_site(output, site_url=site_url, cname=cname or None)
        check(output)

    @app.command("check")
    def check(output: Output = DEFAULT_OUTPUT) -> None:
        """Verify an existing site, including links, tooltips and API coverage."""
        from . import site

        with _report_errors():
            site.check_site(output)
        typer.echo(f"Verified PerfectHash docs site at {output}")

    @app.command("sync")
    def sync() -> None:
        """Regenerate advisor, research, benchmarks and diagram assets."""
        from . import site

        with _report_errors():
            site.sync_assets()

    @app.command("sync-benchmarks")
    def sync_benchmarks(
        benchmarks_repo: Annotated[
            Path | None,
            typer.Option(
                help="Path to local perfecthash-benchmarks repository checkout."
            ),
        ] = None,
        git_ref: Annotated[
            str,
            typer.Option(
                help=(
                    "Git ref inside perfecthash-benchmarks "
                    "(empty string reads working tree)."
                )
            ),
        ] = "origin/main",
    ) -> None:
        """Ingest datasets from perfecthash-benchmarks into benchmarks/data.json."""
        from .build_benchmarks_data import (
            DEFAULT_BENCHMARKS_REPO,
            sync_benchmarks_from_repo,
        )

        with _report_errors():
            repo = benchmarks_repo or DEFAULT_BENCHMARKS_REPO
            json_path, js_path = sync_benchmarks_from_repo(
                repo, git_ref=git_ref or None
            )
            typer.echo(f"Synced benchmarks data to {json_path} and {js_path}")

    @app.command("stage-assets")
    def stage_assets(
        output: Annotated[
            Path | None, typer.Option(help="Stage assets into this site directory.")
        ] = None,
        split_archive: Annotated[
            tuple[Path, Path] | None,
            typer.Option(help="Split RENDERED_SITE into a slim GH_PAGES_DOCS archive."),
        ] = None,
        restore_archive: Annotated[
            tuple[Path, Path] | None,
            typer.Option(help="Restore GH_PAGES_DOCS into OUTPUT_SITE."),
        ] = None,
        upload_release: Annotated[
            bool, typer.Option("--upload-release", help="Upload missing release blobs.")
        ] = False,
    ) -> None:
        """Stage research PDFs, the PDF.js viewer and code exhibits."""
        from . import stage_research_assets

        with _report_errors():
            stage_research_assets.run(
                output=output,
                split_archive=split_archive,
                restore_archive=restore_archive,
                upload_release=upload_release,
            )
