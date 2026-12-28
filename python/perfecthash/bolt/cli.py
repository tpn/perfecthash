# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Commands mounted by perfecthash.cli."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from perfecthash._freethreading import default_worker_threads, require_free_threading

from . import icall, optimize
from .common import check_output, command_errors
from .fdata import convert
from .order import order_symbols
from .profiles import load_profile

app = typer.Typer(
    help="Convert profiles, optimize code layout and train indirect calls.",
    no_args_is_help=True,
)

Binary = Annotated[Path, typer.Option("--binary", exists=True, dir_okay=False)]
Output = Annotated[Path, typer.Option("-o", "--output", dir_okay=False)]
Workers = Annotated[int | None, typer.Option("--workers", min=1, max=64)]
NoGil = Annotated[bool, typer.Option("--require-nogil")]


@app.command()
def fdata(
    binary: Binary,
    output: Output,
    source: Annotated[Path | None, typer.Argument(metavar="INPUT")] = None,
    perf_data: Annotated[Path | None, typer.Option("--perf-data")] = None,
    workers: Workers = None,
    require_nogil: NoGil = False,
) -> None:
    """Convert uncompressed perf.data or .phscope to BOLT text for an ELF.

    Use the recorded executable at its original path for perf.data.
    LBR profiles contain taken branches within the image. Pass
    -infer-fall-throughs to llvm-bolt before block reordering or splitting.
    Scope and IP-only captures provide function weights at offset zero.
    Use those profiles for function ordering only.
    """
    with command_errors():
        if require_nogil:
            require_free_threading("Profile conversion")
        if (source is None) == (perf_data is None):
            raise ValueError("supply exactly one INPUT or --perf-data")
        path = source or perf_data
        assert path is not None
        count = convert(path, binary, output, default_worker_threads(workers))
        typer.echo(f"Wrote {count} records to {output}")


@app.command()
def order(
    source: Path,
    binary: Binary,
    output: Output,
    format: Annotated[str, typer.Option(help="lld, msvc, or gold")] = "lld",
    strategy: Annotated[
        str, typer.Option(help="temporal-phase or frequency")
    ] = "temporal-phase",
    strip_leading_underscore: Annotated[
        bool,
        typer.Option(
            "--strip-leading-underscore",
            help="Remove x86 C decoration for MSVC. PE64 normally uses exact names.",
        ),
    ] = False,
    workers: Workers = None,
    require_nogil: NoGil = False,
) -> None:
    """Order hot functions using perf.data or .phscope epochs.

    Relink with -ffunction-sections and --symbol-ordering-file (LLD),
    --section-ordering-file (gold), or /Gy and /ORDER:@file (MSVC).
    PE64 inputs require a .phscope with recorded linker symbols.
    """
    with command_errors():
        if require_nogil:
            require_free_threading("Temporal ordering")
        check_output(output, source, binary)
        threads = default_worker_threads(workers)
        profile = load_profile(source, binary, threads, mode=strategy)
        lines = order_symbols(
            profile,
            strategy,
            format,
            threads,
            strip_leading_underscore=strip_leading_underscore,
        )
        output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        typer.echo(f"Wrote {len(lines)} entries to {output}")


optimize.register(app)
icall.register(app)
