# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import io
import os
import re
import select
import sys
import threading
from queue import SimpleQueue

import pytest

from perfecthash.ui.phscope_io import FunctionRecord, ModuleRecord, ScopeArtifact
from perfecthash.ui.tui import ScopeTuiRunner, render_tui_frame


def _trace(epochs: int = 140) -> ScopeArtifact:
    trace = ScopeArtifact(
        [ModuleRecord(0, 8192, "program")],
        [FunctionRecord(i * 256, 16, 0, f"fn{i}") for i in range(32)],
    )
    for i in range(epochs):
        trace.append_epoch({i % 32: i + 1}, phase_id=i // 10)
    return trace


def test_tui_frame() -> None:
    trace = _trace()
    frame = render_tui_frame(trace)
    assert frame == render_tui_frame(trace)
    assert "\x1b[38;2;" in frame and "\x1b[48;2;" in frame
    assert "▀" in frame and "⣿" in frame
    assert "iTLB 4 KiB" in frame and "Entropy" in frame
    assert "#139" in frame and "[h/l]" in frame
    assert "By spike" in frame
    for w, h in [(120, 36), (80, 24), (40, 12), (20, 8)]:
        screen = render_tui_frame(trace, width=w, height=h)
        lines = re.sub(r"\x1b\[[0-9;]*m", "", screen).splitlines()
        assert len(lines) == h
        assert all(len(line) == w for line in lines)
    frozen = render_tui_frame(trace, epoch=62, sort="scatter", palette="plasma")
    assert "PAUSED" in frozen and "By scatter" in frozen
    trace.append_epoch({})
    assert render_tui_frame(trace, epoch=62, sort="scatter", palette="plasma") == frozen


class _Screen(io.StringIO):
    """Deliver the renderer's atomic screen patches to the test thread."""

    def __init__(self) -> None:
        super().__init__()
        self.patches: SimpleQueue[str] = SimpleQueue()

    def write(self, s: str, /) -> int:
        if "\x1b[1;1H" in s or "\x1b[2;1H" in s:
            self.patches.put(s)
        return super().write(s)

    def patch(self) -> str:
        return self.patches.get(timeout=5)


def test_tui_empty_and_control_characters() -> None:
    trace = ScopeArtifact(
        [ModuleRecord(0, 4096, "code")],
        [FunctionRecord(0, 16, 0, "bad\x1b[2J")],
    )
    assert "Waiting for epochs" in render_tui_frame(trace)
    trace.append_epoch({})
    assert "0 pages / 0 ideal" in render_tui_frame(trace)
    trace.append_epoch({0: 100})
    frame = render_tui_frame(trace)
    assert "bad?[2J" in frame and "\x1b[2J" not in frame


def test_tui_controls_and_diffs() -> None:
    trace = _trace()
    screen = _Screen()
    exported = threading.Event()
    runner = ScopeTuiRunner(trace, output=screen, export_callback=exported.set)
    runner.start()
    try:
        assert "#139" in screen.patch()
        runner.send_key("DKp")
        pause = screen.patch()
        assert "PAUSED" in pause and "▀" not in pause
        trace.append_epoch({0: 123})
        runner.send_key("\x1b")
        runner.send_key("[")
        runner.send_key("Dsc")
        older = screen.patch()
        assert "#138" in older and "By total" in older and "inferno" in older
        runner.send_key("\xe0")
        runner.send_key("M")
        assert "#139" in screen.patch()
        runner.send_key("\x1b\x1bO")
        runner.send_key("D")
        assert "#138" in screen.patch()
        runner.send_key("\x1bOC")
        assert "#139" in screen.patch()
        runner.send_key("pe")
        resumed = screen.patch()
        assert "#140" in resumed and "LIVE" in resumed and exported.is_set()
        runner.send_key("\x1bq")
        runner.join(timeout=5)
        assert not runner.is_alive()
        assert runner.frames_rendered >= 5
    finally:
        runner.stop()
    assert screen.getvalue().startswith("\x1b[?1049h\x1b[?25l")
    assert screen.getvalue().endswith("\x1b[?25h\x1b[?1049l")


def test_tui_restores_screen_on_failure() -> None:
    def fail() -> None:
        raise ValueError("export failed")

    screen = io.StringIO()
    trace = _trace(20)
    runner = ScopeTuiRunner(trace, output=screen, export_callback=fail)
    runner.send_key("e")
    runner.start()
    with pytest.raises(ValueError, match="export failed"):
        runner.join(timeout=5)
    assert screen.getvalue().endswith("\x1b[?25h\x1b[?1049l")


def test_posix_tui_keyboard(monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform == "win32":
        pytest.skip("POSIX pseudo-terminal")
    import termios

    master, slave = os.openpty()
    with os.fdopen(master, "wb", buffering=0) as keyboard, os.fdopen(slave) as tty:
        monkeypatch.setattr(sys, "stdin", tty)
        attrs = termios.tcgetattr(slave)
        trace = _trace(20)
        screen = _Screen()
        runner = ScopeTuiRunner(trace, output=screen, interactive=True)
        runner.start()
        try:
            assert "LIVE" in screen.patch()
            assert not termios.tcgetattr(slave)[3] & termios.ICANON
            keyboard.write(b"h")
            assert "#18" in screen.patch()
            keyboard.write(b"\x1b[C")
            assert "#19" in screen.patch()
            keyboard.write(b"q")
            runner.join(timeout=5)
            assert not runner.is_alive()
        finally:
            runner.stop()
        if sys.platform == "darwin":
            # Darwin sets PENDIN when restoring canonical mode. A readiness
            # check lets the kernel reprocess input without consuming it.
            select.select([slave], [], [], 0)
        assert termios.tcgetattr(slave) == attrs
