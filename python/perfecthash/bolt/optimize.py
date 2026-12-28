# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Run the Linux profile / rewrite / verify loop."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Annotated

import typer

from perfecthash._freethreading import default_worker_threads, require_free_threading

from .common import check_output, command_errors
from .fdata import convert
from .verify import NoPmu, PerfBin, Rounds, Run, compare, find_perf, verify, workload


def optimize(
    binary: Path,
    output: Annotated[Path, typer.Option("-o", "--output")],
    perf_data: Annotated[Path | None, typer.Option("--perf-data")] = None,
    scope: Annotated[Path | None, typer.Option("--scope")] = None,
    run: Run = None,
    verify_output: Annotated[bool, typer.Option("--verify")] = False,
    perf_bin: PerfBin = None,
    llvm_bolt: Annotated[
        str, typer.Option("--llvm-bolt", envvar="LLVM_BOLT")
    ] = "llvm-bolt",
    workers: Annotated[int | None, typer.Option("--workers", min=1, max=64)] = None,
    require_nogil: Annotated[bool, typer.Option("--require-nogil")] = False,
    rounds: Rounds = 1,
    no_pmu: NoPmu = False,
) -> None:
    """Rewrite an ELF from perf.data or .phscope, or capture LBR with --run.

    Use an unstripped binary linked with --emit-relocs and LLVM BOLT 19
    or compatible. With an existing profile, --run supplies arguments
    for --verify only.
    """
    with command_errors(), tempfile.TemporaryDirectory() as directory:
        if require_nogil:
            require_free_threading("Profile optimization")
        source = perf_data or scope
        if (perf_data and scope) or (source and run is not None and not verify_output):
            raise ValueError("Choose one of --perf-data, --scope or --run")
        if source is None:
            if run is None:
                raise ValueError("Supply --perf-data, --scope or --run")
            source = Path(directory) / "perf.data"
            perf = find_perf(perf_bin)
            if not perf:
                raise RuntimeError("No working Linux perf. Set PERF_BIN or --perf-bin.")
            check_output(output, binary)
            subprocess.run(
                [
                    perf,
                    "record",
                    "-e",
                    "cycles:u",
                    "-j",
                    "any,u",
                    "-o",
                    str(source),
                    "--",
                    *workload(binary, run, binary),
                ],
                stdout=subprocess.DEVNULL,
                check=True,
            )
        else:
            check_output(output, binary, source)
        fdata = Path(directory) / "profile.fdata"
        records = convert(source, binary, fdata, default_worker_threads(workers))
        # Function weights carry no block-level evidence. Splitting on
        # offset-zero samples can move the entire hot loop into cold text.
        with fdata.open("rb") as stream:
            weights_only = stream.readline() == b"no_lbr\n"
        layout = ["-reorder-functions=cdsort"]
        if not weights_only:
            # LBR records taken branches. Have LLVM infer unrecorded
            # fall-through counts from the CFG before splitting hot code.
            layout.extend(
                ["-infer-fall-throughs", "-reorder-blocks=ext-tsp", "-split-functions"]
            )
        # Stage beside the destination so $ORIGIN dependencies still resolve.
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as handle:
            staged = Path(handle.name)
        try:
            result = subprocess.run(
                [
                    llvm_bolt,
                    str(binary.absolute()),
                    f"-data={fdata}",
                    *layout,
                    "-o",
                    str(staged),
                ],
                stdout=subprocess.PIPE,
            )
            typer.echo(result.stdout, err=True, nl=False)
            result.check_returncode()
            if not staged.stat().st_size:
                raise RuntimeError("llvm-bolt produced an empty output")
            report: dict[str, object] = {"records": records, "output": str(output)}
            if verify_output:
                report["verification"] = compare(
                    binary, staged, run, rounds, perf_bin, no_pmu
                )
            staged.replace(output)
            typer.echo(json.dumps(report))
        finally:
            staged.unlink(missing_ok=True)


def register(app: typer.Typer) -> None:
    app.command()(optimize)
    app.command()(verify)
