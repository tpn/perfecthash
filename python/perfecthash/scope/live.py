# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Own web, terminal and checkpoint workers for one capture or replay."""

from __future__ import annotations

import json
import sys
import time
import webbrowser
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen

from ..ui import ScopeTargetController
from ..ui.phscope_io import ScopeArtifact
from ..ui.server import ScopeLiveServer
from ..ui.tui import ScopeTuiRunner
from .export import export


def _busiest(trace: ScopeArtifact) -> int | None:
    # A terminal has no module chooser. Select the busiest named image.
    counts: Counter[int] = Counter()
    for i in range(len(trace)):
        for ordinal, count in trace.counts(i).items():
            fn = trace.functions[ordinal]
            if fn.symbol and "\n" not in fn.symbol and "\r" not in fn.symbol:
                counts[fn.module_index] += count
    return counts.most_common(1)[0][0] if counts else None


def _order_file(trace: ScopeArtifact) -> None:
    module = _busiest(trace)
    if module is None:
        print("No sampled symbols to export.", file=sys.stderr)
        return
    fmt = "msvc" if sys.platform == "win32" else "lld"
    with NamedTemporaryFile(
        dir=".", prefix=f"scope-{module}-", suffix=".order", delete=False
    ) as out:
        out.write(export(trace, fmt, module))


@dataclass(frozen=True)
class Viewers:
    server: ScopeLiveServer | None
    tui: ScopeTuiRunner | None

    def done(self) -> bool:
        if self.tui is not None and not self.tui.is_alive():
            self.tui.join()  # Propagate renderer errors.
            return True
        return False

    def check(self) -> None:
        if self.server is not None:
            url = self.server.url
            with urlopen(url + "/api/meta", timeout=10) as response:
                meta = json.load(response)
            if meta["total_epochs"] != len(self.server.artifact):
                raise RuntimeError("viewer epoch count mismatch")
            path = "/api/diff" if self.server.after is not None else "/api/waterfall"
            with urlopen(url + path + "?rows=4", timeout=10) as response:
                if not response.read(4):
                    raise RuntimeError("empty waterfall")
        if self.tui is not None:
            deadline = time.monotonic() + 10
            while not self.tui.frames_rendered:
                if self.done() or time.monotonic() >= deadline:
                    raise RuntimeError("terminal did not render")
                time.sleep(0.01)


@dataclass(frozen=True)
class Display:
    ui: str = "none"
    host: str = "127.0.0.1"
    port: int = 8765
    open_browser: bool = False
    workers: int | None = None
    interactive: bool | None = None

    @contextmanager
    def open(
        self,
        trace: ScopeArtifact,
        *,
        live: bool = False,
        controller: ScopeTargetController | None = None,
        after: ScopeArtifact | None = None,
    ) -> Iterator[Viewers]:
        with ExitStack() as stack:
            server = None
            if self.ui in ("web", "both"):
                server = stack.enter_context(
                    ScopeLiveServer(
                        trace,
                        after=after,
                        mode="live" if live else "replay",
                        host=self.host,
                        port=self.port,
                        workers=self.workers,
                        controller=controller,
                    )
                )
                print(server.url, file=sys.stderr, flush=True)
                if self.open_browser:
                    webbrowser.open(server.url)
            tui = None
            if self.ui in ("tui", "both"):
                target = after if after is not None else trace
                tui = ScopeTuiRunner(
                    target,
                    output=sys.stderr,
                    interactive=self.interactive,
                    export_callback=(
                        (lambda: _order_file(target))
                        if live or _busiest(target) is not None
                        else None
                    ),
                )
                tui.start()
                stack.callback(tui.stop)
            yield Viewers(server, tui)

    def replay(
        self,
        trace: ScopeArtifact,
        after: ScopeArtifact | None = None,
        *,
        headless_check: bool = False,
    ) -> None:
        if self.ui == "none":
            if headless_check:
                raise ValueError("a viewer is required for --headless-check")
            return
        with self.open(trace, after=after) as views:
            if headless_check or (
                views.server is None
                and not (sys.stdin.isatty() and sys.stderr.isatty())
            ):
                views.check()
                return
            try:
                while not views.done():
                    time.sleep(0.05)
            except KeyboardInterrupt:
                return


def check_destination(path: Path) -> None:
    if not path.exists():
        return
    if not path.is_file():
        raise ValueError("expected a regular capture file")
    with path.open("rb") as existing:
        if existing.read(8) not in (b"", b"PHSCOPE1"):
            raise ValueError("cannot overwrite a non-capture file")


def save_capture(trace: ScopeArtifact, path: Path) -> None:
    # The workload may have written its own output since preflight,
    # including while a large symbol table was being serialized.
    with TemporaryDirectory(dir=path.parent) as folder:
        pending = Path(folder) / path.name
        trace.write(pending)
        check_destination(path)
        pending.replace(path)


class Checkpoints:
    """Coalesce disk snapshots, always publishing a complete readable v1 file.

    Metadata precedes counts on disk, so appending a column changes the
    payload offset. Bound write amplification with progressively longer
    intervals and a final synchronous drain.
    """

    def __init__(
        self, path: Path | None, trace: ScopeArtifact, stack: ExitStack
    ) -> None:
        self.path = path
        self.trace = trace
        self.pool = stack.enter_context(ThreadPoolExecutor(1, "scope-save"))
        self.pending: Future[None] | None = None
        self.deadline = 0.0
        self.started = time.monotonic()

    def update(self, *, final: bool = False) -> None:
        if self.path is None:
            return
        now = time.monotonic()
        if not final and now < self.deadline:
            return
        if self.pending is not None:
            if not final and not self.pending.done():
                return
            self.pending.result()
        self.pending = self.pool.submit(save_capture, self.trace, self.path)
        self.deadline = now + max(0.5, (now - self.started) / 4)
        if final:
            self.pending.result()
