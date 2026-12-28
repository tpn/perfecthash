# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Compare paired executable runs or page footprints in two scope traces."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Annotated

import typer

from perfecthash.ui.phscope_io import ScopeArtifact, summarize

from .common import command_errors

Run = Annotated[
    str | None,
    typer.Option(
        "--run",
        help=(
            "POSIX-quoted arguments or a command using {binary}. No shell. "
            "A leading binary name or path is optional. Use '{binary} name' "
            "to pass the binary name as an argument."
        ),
    ),
]
Rounds = Annotated[int, typer.Option("--rounds", min=1, help="A/B/B/A repetitions.")]
PerfBin = Annotated[
    str | None, typer.Option("--perf-bin", help="Linux perf path or command name.")
]
NoPmu = Annotated[bool, typer.Option("--no-pmu", help="Time without perf stat.")]


def find_perf(explicit: str | None) -> str | None:
    """Probe the executable, since a distribution wrapper can exist but fail."""
    if explicit is not None:
        # Preserve "./perf" as a path. Only bare names use PATH.
        candidates = [
            explicit if os.path.dirname(explicit) else shutil.which(explicit) or ""
        ]
    elif sys.platform == "linux":
        candidates = [os.getenv("PERF_BIN", ""), shutil.which("perf") or ""]
    else:
        return None
    if sys.platform == "linux" and (explicit is None or explicit == "perf"):
        candidates.extend(
            sorted(map(str, Path("/usr/lib").glob("linux-tools-*/perf")), reverse=True)
        )
    for tool in filter(None, candidates):
        try:
            probe = subprocess.run([tool, "--version"], capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0 and probe.stdout.startswith(b"perf version "):
            return tool
    if explicit is not None:
        raise ValueError(f"Cannot run {explicit} --version")
    return None


def workload(binary: Path, run: str | None, baseline: Path) -> list[str]:
    command = shlex.split(run or "")
    executable = str(binary.absolute())
    if any("{binary}" in word for word in command):
        return [word.replace("{binary}", executable) for word in command]
    if command and (
        command[0] == baseline.name or Path(command[0]).resolve() == baseline.resolve()
    ):
        command.pop(0)
    return [executable, *command]


_EVENTS = ("iTLB-load-misses", "L1-icache-load-misses")


def _stat(perf: str, log: Path) -> list[str]:
    events = ",".join(["duration_time", *(f"{e}:u" for e in _EVENTS)])
    return [perf, "stat", "-x", ";", "-o", str(log), "-e", events, "--"]


def _counters(log: Path) -> dict[str, float]:
    result: dict[str, float] = {}
    for line in log.read_text().splitlines():
        fields = line.split(";")
        if len(fields) < 3 or fields[0].startswith("<"):
            continue
        event = fields[2].removesuffix(":u")
        # Hybrid CPUs report the core and atom PMUs separately.
        if event.startswith(("cpu_core/", "cpu_atom/")):
            event = event.split("/")[1]
        if event in _EVENTS:
            result[event] = result.get(event, 0.0) + float(fields[0])
        elif event == "duration_time" and fields[1] == "ns":
            result["wall_seconds"] = float(fields[0]) * 1e-9
    return result


def _delta(a: float, b: float) -> dict[str, float | None]:
    return {"before": a, "after": b, "delta_percent": (b / a - 1) * 100 if a else None}


def compare(
    before: Path,
    after: Path,
    run: str | None,
    rounds: int,
    perf_bin: str | None,
    no_pmu: bool,
) -> dict[str, object]:
    """Collect paired speedups and compare medians without mixing timing sources."""
    perf = None if no_pmu else find_perf(perf_bin)
    left: list[dict[str, float]] = []
    right: list[dict[str, float]] = []
    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory) / "stat"
        prefix = _stat(perf, log) if perf else []
        if prefix:
            # Probe once. A failed workload must never trigger an automatic retry.
            probe = subprocess.run(
                [*prefix, shutil.which("true") or "/bin/true"], capture_output=True
            )
            if probe.returncode or "wall_seconds" not in _counters(log):
                if perf_bin is not None:
                    raise RuntimeError(
                        f"perf stat failed: {probe.stderr.decode(errors='replace')}"
                    )
                prefix = []
        if not prefix and not no_pmu:
            typer.echo("perf stat unavailable. Reporting wall time only.", err=True)

        a = workload(before, run, before)
        b = workload(after, run, before)
        for _ in range(rounds):
            for cmd, results in ((a, left), (b, right), (b, right), (a, left)):
                start = time.perf_counter()
                subprocess.run([*prefix, *cmd], stdout=subprocess.DEVNULL, check=True)
                elapsed = time.perf_counter() - start
                trial = _counters(log) if prefix else {"wall_seconds": elapsed}
                if trial.get("wall_seconds", 0) <= 0:
                    raise RuntimeError("Missing or zero elapsed time")
                results.append(trial)

    summary: dict[str, object] = {
        "rounds": rounds,
        "order": "ABBA",
        "speedup": median(
            a_run["wall_seconds"] / b_run["wall_seconds"]
            for a_run, b_run in zip(left, right, strict=True)
        ),
    }
    for key in ("wall_seconds", *_EVENTS):
        summary[key] = (
            _delta(median(r[key] for r in left), median(r[key] for r in right))
            if all(key in r for r in left + right)
            else None
        )
    return summary


def _scatter(before: Path, after: Path) -> dict[str, object]:
    with ScopeArtifact.open(before) as a, ScopeArtifact.open(after) as b:
        if not len(a) or not len(b):
            raise ValueError("Both traces must contain epochs")
        left, right = (summarize([s.meta(i) for i in range(len(s))]) for s in (a, b))
    return {
        "mean_active_pages_4k": _delta(
            left.mean_active_pages_4k, right.mean_active_pages_4k
        ),
        "mean_scatter_ratio": _delta(left.mean_scatter_ratio, right.mean_scatter_ratio),
        "p95_active_pages_4k": _delta(
            left.p95_active_pages_4k, right.p95_active_pages_4k
        ),
        "p95_scatter_ratio": _delta(left.p95_scatter_ratio, right.p95_scatter_ratio),
    }


def verify(
    before: Path,
    after: Path,
    run: Run = None,
    rounds: Rounds = 1,
    perf_bin: PerfBin = None,
    no_pmu: NoPmu = False,
) -> None:
    """Compare two executables (paired median speedup), or two .phscope traces."""
    with command_errors():
        with before.open("rb") as first, after.open("rb") as second:
            traces = (first.read(8) == b"PHSCOPE1", second.read(8) == b"PHSCOPE1")
        if any(traces) and not all(traces):
            raise ValueError("Cannot compare a trace with an executable")
        if all(traces):
            if run is not None or perf_bin or rounds != 1 or no_pmu:
                raise ValueError("Execution options require executable inputs")
            summary = _scatter(before, after)
        else:
            summary = compare(before, after, run, rounds, perf_bin, no_pmu)
        typer.echo(json.dumps(summary))
