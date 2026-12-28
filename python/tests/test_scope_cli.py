# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock
from urllib.request import urlopen

import pytest
from typer.testing import CliRunner

from perfecthash.cli import app
from perfecthash.scope import capture, cli, live
from perfecthash.scope.capture import Options
from perfecthash.scope.live import Display
from perfecthash.ui.phscope_io import generate_synthetic_phscope

runner = CliRunner()


@pytest.mark.parametrize(("code", "expected"), [(0, 0), (7, 7), (-9, 137), (130, 130)])
def test_run_preserves_child_arguments_and_status(
    monkeypatch: pytest.MonkeyPatch, code: int, expected: int
) -> None:
    run = Mock(return_value=code)
    monkeypatch.setattr(cli, "capture", run)
    command = ["compiler", "--mode", "test", "-o", "test file", "--", "-"]
    result = runner.invoke(
        app,
        [
            "scope",
            "run",
            "--mode",
            "lbr",
            "--ui",
            "both",
            "--port",
            "0",
            "--no-open-browser",
            "--workers",
            "3",
            "--epoch-ms",
            "1",
            "--banks",
            "8",
            "--save",
            "test.phscope",
            "--",
            *command,
        ],
    )
    assert result.exit_code == expected, result.output
    run.assert_called_once_with(
        Options("lbr", 1_000_000, 8, None, Path("test.phscope")),
        Display("both", port=0, workers=3),
        command=command,
    )


def test_attach_defaults_and_nogil_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    capture = Mock(return_value=0)
    gate = Mock(side_effect=RuntimeError("GIL enabled"))
    monkeypatch.setattr(cli, "capture", capture)
    monkeypatch.setattr(cli, "require_free_threading", gate)
    args = ["scope", "attach", "--pid", "19", "--duration-s", "0.2", "--web"]
    rejected = runner.invoke(app, [*args, "--require-nogil"])
    assert rejected.exit_code == 1 and "GIL enabled" in rejected.output
    capture.assert_not_called()
    assert runner.invoke(app, args).exit_code == 0
    capture.assert_called_once_with(Options(duration_s=0.2), Display("web"), pid=19)


@pytest.mark.parametrize(
    "args",
    [
        ["--banks", "1"],
        ["--banks", "9"],
        ["--epoch-ms", "0"],
        ["--epoch-ms", "1001"],
        ["--port", "65536"],
        ["--workers", "0"],
        ["--web", "--tui"],
        ["--ui", "none", "--both"],
        ["--mode", "unknown"],
        ["--duration-s", "0"],
        ["--duration-s", "nan"],
        ["--mode", "hook"],
    ],
)
def test_invalid_attach(args: list[str]) -> None:
    result = runner.invoke(app, ["scope", "attach", "--pid", "19", *args])
    assert result.exit_code != 0


def test_saved_replay_and_split_diff(tmp_path: Path) -> None:
    paths = [tmp_path / name for name in ("before.phscope", "after.phscope")]
    for i, path in enumerate(paths):
        with generate_synthetic_phscope(epochs=36, packed=bool(i)) as trace:
            trace.write(path)
    before, after = map(str, paths)
    viewer = ["--both", "--headless-check", "--port", "0"]
    view = runner.invoke(app, ["scope", "view", before, *viewer])
    assert view.exit_code == 0, view.output
    assert "36 epochs" in view.stdout and "PH / SCOPE" in view.output
    summary = runner.invoke(
        app, ["scope", "summary", before, "--format", "json", "--top", "2"]
    )
    assert summary.exit_code == 0
    assert len(json.loads(summary.stdout)["spikes"]) == 2
    report = tmp_path / "report.json"
    args = ["scope", "diff", before, after, "--format", "json", "-o"]
    diff = runner.invoke(app, [*args, str(report), *viewer])
    assert diff.exit_code == 0, diff.output
    assert json.loads(report.read_text())["delta"]["mean_scatter_ratio"] < 0
    data = paths[0].read_bytes()
    assert runner.invoke(app, [*args, before]).exit_code != 0
    assert paths[0].read_bytes() == data


def test_headless_diff_defaults_to_web(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "saved.phscope"
    with generate_synthetic_phscope(epochs=4, functions=16) as trace:
        trace.write(path)
    probe = Mock(wraps=urlopen)
    monkeypatch.setattr(live, "urlopen", probe)
    result = runner.invoke(
        app, ["scope", "diff", str(path), str(path), "--headless-check", "--port", "0"]
    )
    assert result.exit_code == 0, result.output
    assert any("/api/diff?" in call.args[0] for call in probe.call_args_list)
    assert "PH / SCOPE" not in result.output


def test_headless_diff_rejects_no_viewer_before_writing(tmp_path: Path) -> None:
    path = tmp_path / "saved.phscope"
    with generate_synthetic_phscope(epochs=4, functions=16) as trace:
        trace.write(path)
    report = tmp_path / "report.md"
    report.write_bytes(b"previous report")
    args = ["scope", "diff", str(path), str(path), "--headless-check", "--ui", "none"]
    result = runner.invoke(app, [*args, "-o", str(report)])
    assert result.exit_code == 2 and "requires a viewer" in result.output
    assert report.read_bytes() == b"previous report"


def test_run_protects_unrelated_output_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "notes.phscope"
    path.write_bytes(b"unrelated content")
    launch = Mock(side_effect=AssertionError("unexpected launch"))
    monkeypatch.setattr(capture, "_child", launch)
    result = runner.invoke(app, ["scope", "run", "--save", str(path), "--", "compiler"])
    assert result.exit_code == 1 and "non-capture" in result.output
    launch.assert_not_called()
    assert path.read_bytes() == b"unrelated content"


def test_invalid_capture_is_a_cli_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.phscope"
    path.write_bytes(b"truncated")
    result = runner.invoke(app, ["scope", "summary", str(path)])
    assert result.exit_code == 1 and "truncated" in result.output
