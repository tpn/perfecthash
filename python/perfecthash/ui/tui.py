# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Terminal scope. Each character holds two execution bands for one epoch."""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from queue import Empty, SimpleQueue
from typing import TextIO

from .._freethreading import RuntimeThreadingInfo
from ..scope.demangle import SYMBOL_MODES, SymbolMode, demangle_symbol
from .phscope_io import BandLayout, ScopeArtifact

_RESET = "\x1b[0m"
_ACCENT = "\x1b[38;2;105;222;199m"
_MUTED = "\x1b[38;2;147;163;185m"
_GUTTER = 17
_SORTS = ("spike", "total", "scatter")
_PALETTES = {
    "turbo": ("101824", "3f46b0", "24b5ec", "38e594", "c6e64c", "ff9129", "fa3851"),
    "inferno": ("110d1d", "361063", "7b2082", "c33b53", "ed6929", "f8bd37", "fcfdb7"),
    "viridis": ("151127", "443681", "30688e", "21918c", "35b779", "90d743", "fde725"),
    "plasma": ("131131", "5302a3", "9c179e", "cc4778", "ed7953", "fdb32f", "f0f921"),
}


def _rgb(code: str) -> str:
    return ";".join(str(value) for value in bytes.fromhex(code))


def _bars(values: Sequence[float]) -> str:
    # Dot pairs from the bottom up: 7/8, 3/6, 2/5, 1/4.
    peak = max(values, default=0) or 1
    return "".join("⠀⡀⣀⣄⣤⣦⣶⣷⣿"[math.ceil(value / peak * 8)] for value in values)


class _Window:
    """Thread-local sliding view of immutable columns from an append-only trace."""

    start = 0
    layout: BandLayout | None = None
    columns: tuple[tuple[float, ...], ...] = ()

    def read(self, trace: ScopeArtifact, rows: int, start: int, end: int) -> None:
        # Reuse the overlap when following live epochs or scrubbing in either
        # direction. A resize can change the mapping of functions to rows.
        if self.layout is None or len(self.layout.row_labels) != rows:
            self.layout = trace.layout(rows)
            self.columns = ()
        left = max(start, self.start)
        right = min(end, self.start + len(self.columns))
        if left >= right:
            self.columns = trace.waterfall(rows, start, end, layout=self.layout)
        else:
            columns = self.columns[left - self.start : right - self.start]
            if start < left:
                columns = (
                    trace.waterfall(rows, start, left, layout=self.layout) + columns
                )
            if right < end:
                columns += trace.waterfall(rows, right, end, layout=self.layout)
            self.columns = columns
        self.start = start

    def heatmap(self, rows: int, palette: str, pad: str) -> Iterator[str]:
        colors = [_rgb(code) for code in _PALETTES[palette]]
        peak = max((max(col) for col in self.columns), default=0)
        scale = math.log1p(peak or 1)
        lut = [[f"\x1b[38;2;{fg}m\x1b[48;2;{bg}m" for bg in colors] for fg in colors]
        for y in range(0, rows, 2):
            cells = [_MUTED, f"  {y:04d}/{y+1:04d}".ljust(_GUTTER), pad]
            last = ""
            for col in self.columns:
                fg = math.ceil(math.log1p(col[y]) / scale * (len(colors) - 1))
                bg = math.ceil(math.log1p(col[y + 1]) / scale * (len(colors) - 1))
                color = lut[fg][bg]
                if color != last:
                    cells.append(color)
                    last = color
                cells.append("▀")
            yield "".join(cells) + _RESET


def _frame(
    trace: ScopeArtifact,
    window: _Window,
    width: int,
    height: int,
    epoch: int | None,
    sort: str,
    palette: str,
    badge: str,
    status: str,
    symbols: SymbolMode = "qualified",
) -> list[str]:
    if sort not in _SORTS or palette not in _PALETTES or symbols not in SYMBOL_MODES:
        raise ValueError("unknown scope sort, palette or symbol mode")
    if width <= 0 or height <= 0:
        raise ValueError("terminal dimensions must be positive")

    def text(line: str, color: str = "") -> str:
        return color + line[:width].ljust(width) + _RESET

    end = len(trace)
    if epoch is not None:
        end = min(end, max(0, epoch + 1))
    mode = "LIVE" if epoch is None else "PAUSED"
    lines = [text(f"  PH / SCOPE   {mode}   {palette}   {badge}   {status}", _ACCENT)]
    keys = (
        "[p] pause  [h/l] scrub  [s] sort  [n] names  [c] color  [e] export  [q] quit"
    )
    if end and width >= 40 and height >= 12:
        start = max(0, end - (width - _GUTTER))
        metas = [trace.meta(i) for i in range(start, end)]
        now = metas[-1]
        lines.append(
            text(
                f"  #{end-1}   {now.start_ns/1e9:.3f} s   Phase {now.phase_id}"
                f"   {now.active_functions:,} functions"
                f"   Entropy {now.entropy_bits:.2f} bits"
            )
        )
        lines.append(
            text(
                f"  iTLB 4 KiB   {now.active_pages_4k:,} pages /"
                f" {now.ideal_packed_pages_4k:,} ideal"
                f"   {now.scatter_ratio:.2f}x scatter"
            )
        )
        lines.append(
            text(
                f"  BANDS          Execution   log(1 + count)   #{start} → #{end-1}",
                _MUTED,
            )
        )
        ranks = min(6, height // 6)
        rows = 2 * (height - ranks - 9)
        window.read(trace, rows, start, end)
        pad = " " * (width - _GUTTER - len(metas))
        lines.extend(window.heatmap(rows, palette, pad))
        series: dict[str, Sequence[float]] = {
            "total": [m.total_events for m in metas],
            "spike": [m.top_spike_delta for m in metas],
            "scatter": [m.scatter_ratio for m in metas],
        }
        for name, values in series.items():
            label = f"  {name:<7}{values[-1]:>7.3g} "[:_GUTTER]
            lines.append(_ACCENT + label + pad + _bars(values) + _RESET)
        heading = (
            "Leading symbol"
            if symbols == "qualified"
            else f"Leading symbol ({symbols})"
        )
        lines.append(
            text(
                f"  By {sort:<8}  Epoch   Phase     Events"
                f"     Spike   Scatter   {heading}",
                _MUTED,
            )
        )
        ranked = sorted(range(len(metas)), key=series[sort].__getitem__, reverse=True)
        for rank, i in enumerate(ranked[:ranks], 1):
            meta = metas[i]
            ordinal = meta.top_spike_ordinal
            symbol = "-"
            if ordinal != 0xFFFFFFFF:
                # Never replay terminal controls from symbols in a capture.
                name = demangle_symbol(trace.functions[ordinal].symbol, symbols)[:width]
                symbol = "".join(c if " " <= c <= "~" else "?" for c in name)
            lines.append(
                text(
                    f"  {rank:2d}      {start+i:>10}   {meta.phase_id:>5}"
                    f"   {meta.total_events:>8,}   {meta.top_spike_delta:>7.1f}"
                    f"   {meta.scatter_ratio:>6.2f}x   {symbol}"
                )
            )
    else:
        lines.append(text("  Waiting for epochs" if not end else "  Resize to 40 x 12"))
    lines.extend([text("")] * (height - len(lines) - 1))
    lines.append(text("  " + keys, _MUTED))
    return lines[:height]


def render_tui_frame(
    snapshot: ScopeArtifact,
    *,
    width: int = 120,
    height: int = 36,
    epoch: int | None = None,
    sort: str = "spike",
    palette: str = "turbo",
    symbols: SymbolMode = "qualified",
) -> str:
    """Render a deterministic ANSI snapshot ending at the given epoch or latest."""
    return "\n".join(
        _frame(
            snapshot, _Window(), width, height, epoch, sort, palette, "", "", symbols
        )
    )


@contextmanager
def _keyboard(interactive: bool) -> Iterator[Callable[[], str]]:
    if not interactive:
        yield lambda: ""
    elif sys.platform == "win32":
        import msvcrt

        def poll() -> str:
            return msvcrt.getwch() if msvcrt.kbhit() else ""

        yield poll
    else:
        import select
        import termios
        import tty

        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)

        def read_keys() -> str:
            if select.select([fd], [], [], 0)[0]:
                return os.read(fd, 64).decode("ascii", errors="ignore")
            return ""

        try:
            tty.setcbreak(fd, termios.TCSANOW)
            yield read_keys
        finally:
            termios.tcsetattr(fd, termios.TCSANOW, saved)
            if sys.platform == "darwin" and saved[3] & termios.ICANON:
                # Darwin sets PENDIN when re-entering canonical mode. A
                # readiness check reprocesses queued input without flushing it.
                select.select([fd], [], [], 0)


class ScopeTuiRunner(threading.Thread):
    """One 60 Hz terminal owner. Supply a callback to bind [e] to an exporter."""

    def __init__(
        self,
        artifact: ScopeArtifact,
        *,
        output: TextIO | None = None,
        interactive: bool | None = None,
        export_callback: Callable[[], None] | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        super().__init__(name="scope-tui", daemon=True)
        self._trace = artifact
        self._out = output if output is not None else sys.stdout
        if interactive is None:
            interactive = self._out.isatty() and sys.stdin.isatty()
        self._interactive = interactive
        self._export = export_callback
        self._width = width
        self._height = height
        self._quit = threading.Event()
        self._keys: SimpleQueue[str] = SimpleQueue()
        self._lock = threading.Lock()
        self._frames = 0
        self._error: BaseException | None = None

    @property
    def frames_rendered(self) -> int:
        with self._lock:
            return self._frames

    def send_key(self, key: str) -> None:
        """Queue the same input as a terminal, including escape sequences."""
        self._keys.put(key)

    def stop(self) -> None:
        self._quit.set()
        if self.ident is not None and self is not threading.current_thread():
            self.join()

    def join(self, timeout: float | None = None) -> None:
        super().join(timeout)
        with self._lock:
            if self._error is not None:
                raise self._error

    def run(self) -> None:
        try:
            with _keyboard(self._interactive) as poll:
                try:
                    self._out.write("\x1b[?1049h\x1b[?25l")
                    self._loop(poll)
                finally:
                    self._out.write(_RESET + "\x1b[?25h\x1b[?1049l")
                    self._out.flush()
        except BaseException as exc:
            with self._lock:
                self._error = exc

    def _loop(self, poll: Callable[[], str]) -> None:
        previous: list[str] = []
        window = _Window()
        badge = RuntimeThreadingInfo.current().badge_text
        epoch: int | None = None
        sort = palette = symbol_idx = 0
        status = ""
        # A terminal may split an escape sequence across polling intervals.
        arrows = {
            "\x1b[D": "h",
            "\x1b[C": "l",
            "\x1bOD": "h",
            "\x1bOC": "l",
            "\x00K": "h",
            "\x00M": "l",
            "\xe0K": "h",
            "\xe0M": "l",
        }
        prefix = ""
        deadline = time.monotonic()
        while not self._quit.is_set():
            keys = poll()
            while True:
                try:
                    keys += self._keys.get_nowait()
                except Empty:
                    break
            for key in keys:
                if key in "\x1b\x00\xe0":
                    prefix = key
                    continue
                sequence = prefix + key
                if sequence in arrows:
                    key = arrows[sequence]
                elif any(arrow.startswith(sequence) for arrow in arrows):
                    prefix = sequence
                    continue
                prefix = ""
                last = len(self._trace) - 1
                if key == "q":
                    return
                if key == "p":
                    epoch = last if epoch is None else None
                elif key in "hl":
                    current = last if epoch is None else epoch
                    step = -1 if key == "h" else 1
                    epoch = min(last, max(0, current + step))
                elif key == "s":
                    sort = (sort + 1) % len(_SORTS)
                elif key == "n":
                    symbol_idx = (symbol_idx + 1) % len(SYMBOL_MODES)
                    status = f"Names: {SYMBOL_MODES[symbol_idx]}"
                elif key == "c":
                    palette = (palette + 1) % len(_PALETTES)
                elif key == "e":
                    status = "No exporter"
                    if self._export:
                        self._export()
                        status = "Exported"

            width, height = (120, 36)
            if self._interactive and self._out.isatty():
                cols, lines = os.get_terminal_size(self._out.fileno())
                width, height = cols or width, lines or height
            frame = _frame(
                self._trace,
                window,
                self._width or width,
                self._height or height,
                epoch,
                _SORTS[sort],
                tuple(_PALETTES)[palette],
                badge,
                status,
                SYMBOL_MODES[symbol_idx],
            )
            changes = "".join(
                f"\x1b[{i+1};1H{line}"
                for i, line in enumerate(frame)
                if i >= len(previous) or previous[i] != line
            )
            if changes:
                self._out.write(changes)
                self._out.flush()
            previous = frame
            with self._lock:
                self._frames += 1
            now = time.monotonic()
            deadline = max(now, deadline + 1 / 60)
            self._quit.wait(deadline - now)
