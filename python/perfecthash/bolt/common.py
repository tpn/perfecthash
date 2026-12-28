# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Shared command diagnostics and output checks."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import typer


@contextmanager
def command_errors() -> Iterator[None]:
    try:
        yield
    except typer.Exit:
        raise
    except (
        ValueError,
        OSError,
        RuntimeError,
        OverflowError,
        subprocess.CalledProcessError,
    ) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc


def check_output(output: Path, *inputs: Path) -> None:
    if output.exists() and any(output.samefile(item) for item in inputs):
        raise ValueError(f"output would overwrite an input: {output}")
