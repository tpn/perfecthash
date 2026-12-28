# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import typer
from typer.testing import CliRunner

from perfecthash import _telemetry
from perfecthash.bolt import icall

app = typer.Typer()
icall.register(app)
runner = CliRunner()


def test_static_flags(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter source.c"
    adapter.touch()
    with (
        patch.object(icall, "_library", return_value=Path("shim.so")),
        patch.object(_telemetry, "find_icall_pgo_adapter_path", return_value=adapter),
    ):
        result = runner.invoke(app, ["icall-ldflags"])
    assert result.exit_code == 0
    assert shlex.split(result.stdout) == [
        str(adapter.resolve()),
        "-Wl,--wrap=__llvm_profile_instrument_target",
        "shim.so",
        "-Xlinker",
        "-rpath",
        "-Xlinker",
        ".",
    ]


@pytest.mark.parametrize("inherited", [False, True])
def test_run_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, inherited: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LD_PRELOAD", "other.so")
    prefix = "inherited" if inherited else "default"
    if inherited:
        monkeypatch.setenv("LLVM_PROFILE_FILE", "inherited_%m.profraw")
    else:
        monkeypatch.delenv("LLVM_PROFILE_FILE", raising=False)
    monkeypatch.setenv("LLVM_PROFDATA", "llvm-profdata")
    Path(f"{prefix}_99_0.profraw").touch()
    profile = Path(f"{prefix}_123_0.profraw")

    def invoke(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[0] == "program":
            profile.touch()
            return subprocess.CompletedProcess(args, 0)
        assert args[-1] == str(profile.resolve())
        return subprocess.CompletedProcess(
            args,
            0,
            stdout=(
                "  [ 0, name, 200 ] (80%)\n  [ 0, other, 50 ] (20%)\n"
                "  Total number of sites with values: 1\n"
            ),
        )

    with (
        patch.object(icall, "_library", return_value=Path("shim.so")) as find,
        patch.object(subprocess, "run", side_effect=invoke) as run,
    ):
        result = runner.invoke(
            app,
            [
                "icall-run",
                "--env",
                "A=x=y",
                "--env",
                "B=",
                "--library",
                "shim.so",
                "--",
                "program",
                "--env",
                "arg with space",
            ],
        )
    assert result.exit_code == 0
    assert run.call_count == 2
    find.assert_called_once_with(Path("shim.so"))
    call = run.call_args_list[0]
    assert call.args[0] == ["program", "--env", "arg with space"]
    child = call.kwargs["env"]
    assert child["A"] == "x=y" and child["B"] == ""
    assert child["LD_PRELOAD"] == "shim.so other.so"
    assert os.environ["LD_PRELOAD"] == "other.so"
    assert "sites=1 site-targets=2 indirect-calls=250" in result.output
    assert f"{prefix}_99" not in result.output
    assert child["LLVM_PROFILE_FILE"] == f"{prefix}_%m.profraw"
    assert ("LLVM_PROFILE_FILE" in os.environ) == inherited


@pytest.mark.parametrize(("code", "expected"), [(7, 7), (-9, 137)])
def test_run_errors(code: int, expected: int) -> None:
    with (
        patch.object(icall, "_library", return_value=Path("shim.so")),
        patch.object(subprocess, "run") as run,
    ):
        run.return_value.returncode = code
        error = runner.invoke(app, ["icall-run", "--env", "bad", "--", "program"])
        assert error.exit_code == 2 and "KEY=VALUE" in error.output
        run.assert_not_called()
        assert runner.invoke(app, ["icall-run", "--", "program"]).exit_code == expected


def test_clang_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clang = shutil.which("clang")
    if not clang or not _telemetry.find_icall_pgo_library_path():
        pytest.skip("Linux indirect-call shim and Clang required")
    tool = subprocess.check_output(
        [clang, "-print-prog-name=llvm-profdata"], text=True
    ).strip()
    if not shutil.which(tool):
        pytest.skip("llvm-profdata required")
    monkeypatch.setenv("LLVM_PROFDATA", tool)
    flags = runner.invoke(app, ["icall-ldflags"])
    assert flags.exit_code == 0
    root = Path(__file__).resolve().parents[2]
    target = tmp_path / "workload"
    # Some distributions install the compiler without compiler-rt.
    probe = subprocess.run(
        [clang, "-fprofile-generate", "-x", "c", "-", "-o", tmp_path / "probe"],
        input=b"int main(void) { return 0; }",
    )
    if probe.returncode:
        pytest.skip("Clang profiling runtime unavailable")
    subprocess.run(
        [
            clang,
            f"-fprofile-generate={tmp_path / 'embedded'}",
            "-fprofile-update=atomic",
            "-pthread",
            "-O2",
            "-I",
            root / "include",
            root / "tests/PhTelemetry/IcallTests.c",
            *shlex.split(flags.stdout),
            "-o",
            target,
        ],
        check=True,
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLVM_PROFILE_FILE", raising=False)
    default = runner.invoke(app, ["icall-run", "--", str(target)])
    assert default.exit_code == 0 and "indirect-calls=80000" in default.output
    assert len(list(tmp_path.glob("default_*.profraw"))) == 1
    assert "LLVM_PROFILE_FILE" not in os.environ

    monkeypatch.setenv("LLVM_PROFILE_FILE", "inherited.profraw")
    profile = tmp_path / "result.profraw"
    run = runner.invoke(
        app,
        ["icall-run", "--env", f"LLVM_PROFILE_FILE={profile}", "--", str(target)],
    )
    assert run.exit_code == 0 and "indirect-calls=80000" in run.output
    assert profile.is_file() and not Path("inherited.profraw").exists()


def test_stats_discovery_is_optional() -> None:
    with (
        patch.object(icall, "_library", return_value=Path("shim.so")),
        patch.object(icall, "_profiles", side_effect=PermissionError("scan")),
        patch.object(subprocess, "run") as run,
    ):
        run.return_value.returncode = 0
        result = runner.invoke(app, ["icall-run", "--", "program"])
    assert result.exit_code == 0 and "statistics unavailable" in result.output
    run.assert_called_once()
