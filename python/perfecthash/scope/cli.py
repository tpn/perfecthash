# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""The optional 'ph scope' Typer command group."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from .._freethreading import require_free_threading
from ..ui.phscope_io import ScopeArtifact
from . import report
from .capture import Options, capture
from .live import Display
from .studio import serve

app = typer.Typer(
    no_args_is_help=True,
    help="Capture live execution and inspect phases, hitches and code locality.",
)


class Mode(StrEnum):
    auto = "auto"
    lbr = "lbr"
    hook = "hook"
    pmu = "pmu"
    pss = "pss"


class CounterMode(StrEnum):
    interlocked = "interlocked"
    striped = "striped"
    ring_simd = "ring_simd"


class Granularity(StrEnum):
    entry = "entry"
    entry_exit = "entry_exit"


class UI(StrEnum):
    none = "none"
    tui = "tui"
    web = "web"
    both = "both"


class Format(StrEnum):
    markdown = "markdown"
    json = "json"


class SymbolFormat(StrEnum):
    qualified = "qualified"
    signature = "signature"
    raw = "raw"


Epoch = Annotated[int, typer.Option(min=1, max=1000, help="Epoch period (ms).")]
Banks = Annotated[int, typer.Option(min=2, max=8, help="Concurrent lookup banks.")]
Workers = Annotated[int | None, typer.Option(min=1)]
Pdb = Annotated[
    list[str] | None,
    typer.Option("--pdb", help="Windows symbols: [MODULE=]PATH (repeatable)."),
]
Modules = Annotated[
    list[str] | None,
    typer.Option(
        "--module",
        help="Name or glob (repeatable). On Windows use --module=*.dll for globs.",
    ),
]
MaxFunctions = Annotated[
    int | None,
    typer.Option(min=1, max=1048576, help="Function limit (hooks default to 16384)."),
]
Duration = Annotated[
    float | None, typer.Option(min=0, help="Stop after this many seconds.")
]
Port = Annotated[
    int, typer.Option(min=0, max=65535, help="HTTP port (0 for automatic).")
]
CapturePath = Annotated[Path, typer.Argument(exists=True, dir_okay=False)]
Save = Annotated[
    Path | None, typer.Option(dir_okay=False, help="Save a .phscope capture.")
]


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except (OSError, ValueError, RuntimeError, OverflowError) as error:
        typer.echo(f"ph scope: {error}", err=True)
        raise typer.Exit(1) from error


def _display(
    ui: UI | None,
    tui: bool,
    web: bool,
    both: bool,
    host: str,
    port: int,
    open_browser: bool,
    workers: int | None,
    require_nogil: bool,
    default: UI = UI.none,
) -> Display:
    if require_nogil:
        require_free_threading("ph scope")
    selected = [
        name for name, flag in ((UI.tui, tui), (UI.web, web), (UI.both, both)) if flag
    ]
    if ui is not None:
        selected.append(ui)
    if len(set(selected)) > 1:
        raise typer.BadParameter("choose one display, or use --both")
    return Display(
        selected[0] if selected else default, host, port, open_browser, workers
    )


def _status(code: int) -> None:
    if code:
        raise typer.Exit(code if code > 0 else 128 - code)


@app.command()
def studio(
    host: str = "127.0.0.1",
    port: Port = 8765,
    open_browser: bool = True,
    workers: Workers = None,
    require_nogil: bool = False,
) -> None:
    """Pick a process, associate symbols and control live capture in the browser.

    Only expose the controller to trusted clients. Anyone with access can
    select processes and install hooks under the server account.
    """
    with _errors():
        serve(
            _display(
                UI.web,
                False,
                False,
                False,
                host,
                port,
                open_browser,
                workers,
                require_nogil,
            )
        )


@app.command()
def run(
    command: Annotated[
        list[str], typer.Argument(help="Use -- before the command and its arguments.")
    ],
    mode: Mode = Mode.auto,
    pdb: Pdb = None,
    force_pdb: bool = False,
    module: Modules = None,
    symbol_filter: str = "",
    max_functions: MaxFunctions = None,
    counter_mode: CounterMode = CounterMode.ring_simd,
    granularity: Granularity = Granularity.entry,
    ui: UI | None = None,
    tui: bool = False,
    web: bool = False,
    both: bool = False,
    host: str = "127.0.0.1",
    port: Port = 8765,
    open_browser: bool = False,
    epoch_ms: Epoch = 10,
    banks: Banks = 4,
    workers: Workers = None,
    require_nogil: bool = False,
    save: Save = None,
    duration_s: Duration = None,
) -> None:
    """Launch a command. Auto tries LBR calls, all branches, then IP sampling.

    Sampling covers one process and its initial images. Linux requires
    perf access and libatomic.so.1. Windows uses thread snapshots.
    The child keeps terminal input during sampling. The TUI is display-only.
    Use attach for interactive controls.

    When a time limit or viewer stop ends sampling, run requests child
    termination and normally returns 0. If the child handles termination and
    exits with a positive status, run returns that status. Ctrl-C returns 130.

    Windows x64 hook mode attaches at startup, after the loader publishes
    the main executable. Early calls can be missed. Use --module to select
    startup DLLs (up to two seconds). A PDB only labels a selected image.
    With a module glob, qualify renamed PDBs as --pdb MODULE=PATH.
    Keep selected modules loaded until detach. Use --symbol-filter for
    a substring or glob.

    For Linux hook mode, launch a -finstrument-functions executable directly,
    without wrappers or child processes. Join all threads and exit normally
    before any deadline to publish one exact epoch. This shim does not
    support filters or Windows live counter and granularity controls.
    """
    with _errors():
        display = _display(
            ui, tui, web, both, host, port, open_browser, workers, require_nogil
        )
        options = Options(
            mode,
            epoch_ms * 1_000_000,
            banks,
            duration_s,
            save,
            pdb=tuple(pdb or ()),
            force_pdb=force_pdb,
            modules=tuple(module or ()),
            symbol_filter=symbol_filter,
            max_functions=max_functions,
            counter_mode=counter_mode,
            granularity=granularity,
        )
        code = capture(options, display, command=command)
    _status(code)


@app.command()
def attach(
    pid: Annotated[int | None, typer.Option(min=1, max=0xFFFFFFFF)] = None,
    mode: Mode = Mode.auto,
    pdb: Pdb = None,
    force_pdb: bool = False,
    module: Modules = None,
    symbol_filter: str = "",
    max_functions: MaxFunctions = None,
    counter_mode: CounterMode = CounterMode.ring_simd,
    granularity: Granularity = Granularity.entry,
    ui: UI | None = None,
    tui: bool = False,
    web: bool = False,
    both: bool = False,
    host: str = "127.0.0.1",
    port: Port = 8765,
    open_browser: bool | None = None,
    epoch_ms: Epoch = 10,
    banks: Banks = 4,
    workers: Workers = None,
    require_nogil: bool = False,
    save: Save = None,
    duration_s: Duration = None,
) -> None:
    """Sample one process until exit, Ctrl-C, q or the time limit.

    Omit --pid with --web to choose capture settings in the picker.
    Windows x64 hooks default to the main executable. Keep selected
    modules loaded until detach. Use --symbol-filter for a substring or glob.

    Linux requires perf access and libatomic.so.1. The function table
    describes images loaded at attach time.
    """
    with _errors():
        if open_browser is None:
            open_browser = pid is None
        display = _display(
            ui, tui, web, both, host, port, open_browser, workers, require_nogil
        )
        options = Options(
            mode,
            epoch_ms * 1_000_000,
            banks,
            duration_s,
            save,
            pdb=tuple(pdb or ()),
            force_pdb=force_pdb,
            modules=tuple(module or ()),
            symbol_filter=symbol_filter,
            max_functions=max_functions,
            counter_mode=counter_mode,
            granularity=granularity,
        )
        if pid is None:
            if display.ui != UI.web:
                raise typer.BadParameter("--pid is required unless using --web")
            if options != Options():
                raise typer.BadParameter("capture options require --pid")
            serve(display)
            return
        code = capture(options, display, pid=pid)
    _status(code)


@app.command()
def view(
    path: CapturePath,
    ui: UI | None = None,
    tui: bool = False,
    web: bool = False,
    both: bool = False,
    host: str = "127.0.0.1",
    port: Port = 8765,
    open_browser: bool = False,
    workers: Workers = None,
    require_nogil: bool = False,
    headless_check: bool = False,
) -> None:
    """Replay a capture. Use --headless-check to probe the viewer and exit."""
    with _errors(), ScopeArtifact.open(path) as trace:
        display = _display(
            ui,
            tui,
            web,
            both,
            host,
            port,
            open_browser and not headless_check,
            workers,
            require_nogil,
            UI.web,
        )
        if display.ui == "none":
            raise typer.BadParameter("view needs a display")
        display.replay(trace, headless_check=headless_check)
        if headless_check:
            typer.echo(f"OK · {len(trace)} epochs")


@app.command()
def diff(
    before: CapturePath,
    after: CapturePath,
    ui: UI | None = None,
    tui: bool = False,
    web: bool = False,
    both: bool = False,
    host: str = "127.0.0.1",
    port: Port = 8765,
    open_browser: bool = False,
    workers: Workers = None,
    require_nogil: bool = False,
    format: Format = Format.markdown,
    output: Annotated[
        Path | None, typer.Option("-o", "--output", dir_okay=False)
    ] = None,
    headless_check: bool = False,
) -> None:
    """Compare captures. The terminal follows After, the browser shows both."""
    with (
        _errors(),
        ScopeArtifact.open(before) as left,
        ScopeArtifact.open(after) as right,
    ):
        display = _display(
            ui,
            tui,
            web,
            both,
            host,
            port,
            open_browser and not headless_check,
            workers,
            require_nogil,
            UI.web if headless_check else UI.none,
        )
        if headless_check and display.ui == "none":
            raise typer.BadParameter("--headless-check requires a viewer")
        result = report.diff(left, right, format)
        if output:
            if output.exists() and (output.samefile(before) or output.samefile(after)):
                raise ValueError("report would overwrite an input capture")
            output.write_text(result + "\n", encoding="utf-8")
        else:
            typer.echo(result)
        display.replay(left, right, headless_check=headless_check)


@app.command()
def summary(
    path: CapturePath,
    format: Format = Format.markdown,
    top: Annotated[int, typer.Option(min=1)] = 20,
    symbols: Annotated[
        SymbolFormat,
        typer.Option(help="C++ symbol display mode (qualified, signature or raw)."),
    ] = SymbolFormat.qualified,
) -> None:
    """Rank phase transitions and hitch spikes against the prior moving average."""
    with _errors(), ScopeArtifact.open(path) as trace:
        typer.echo(report.summary(trace, top, format, symbols=symbols.value))
