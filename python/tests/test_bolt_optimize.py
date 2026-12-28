# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise the optimizer without PMU access, and run BOLT when installed."""

from __future__ import annotations

import json
import platform
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
from typer.testing import CliRunner

from perfecthash.bolt import optimize, profiles, verify
from perfecthash.bolt.elf_symbols import read_symbols
from perfecthash.ui.phscope_io import (
    FunctionRecord,
    ModuleRecord,
    ScopeArtifact,
    generate_synthetic_phscope,
)

app = typer.Typer()
optimize.register(app)
runner = CliRunner()


def test_perf_discovery_skips_broken_wrappers(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = []

    def probe(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert cmd[1:] == ["--version"]
        attempts.append(cmd[0])
        if cmd[0] == "stale":
            raise FileNotFoundError
        if cmd[0] == "wrapper":
            return subprocess.CompletedProcess(cmd, 1, b"perf not found for kernel")
        return subprocess.CompletedProcess(cmd, 0, b"perf version 6.8")

    monkeypatch.setattr(verify, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setenv("PERF_BIN", "stale")
    monkeypatch.setattr(shutil, "which", lambda _: "wrapper")
    tool = Path("linux-tools-test/perf")
    monkeypatch.setattr(Path, "glob", lambda *args: iter([tool]))
    monkeypatch.setattr(subprocess, "run", probe)
    assert verify.find_perf(None) == str(tool)
    assert attempts == ["stale", "wrapper", str(tool)]
    attempts.clear()
    assert verify.find_perf("perf") == str(tool)
    assert attempts == ["wrapper", str(tool)]
    monkeypatch.setattr(shutil, "which", lambda cmd: str(tool))
    assert verify.find_perf("perf-custom") == str(tool)
    assert verify.find_perf("./perf") == "./perf"


def test_workload_substitutes_after_splitting(tmp_path: Path) -> None:
    baseline, candidate = tmp_path / "old image", tmp_path / "new image"
    run = 'driver "--option={binary}" "space {binary}"'
    for image in (baseline, candidate):
        assert verify.workload(image, run, baseline) == [
            "driver",
            f"--option={image}",
            f"space {image}",
        ]


def test_capture_and_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    binary, output = tmp_path / "a", tmp_path / "b"
    binary.write_bytes(b"original")
    trials = []

    def convert(source: Path, image: Path, dest: Path, workers: int) -> int:
        assert image == binary and workers == 8
        assert source.read_bytes() == b"recording"
        dest.write_bytes(b"profile")
        return 7

    def fake(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert cmd[0] in ("./perf", "optimizer")
        if cmd[0] == "optimizer":
            assert cmd[1] == str(binary)
            assert Path(cmd[2].removeprefix("-data=")).read_bytes() == b"profile"
            assert cmd[3:7] == [
                "-reorder-functions=cdsort",
                "-infer-fall-throughs",
                "-reorder-blocks=ext-tsp",
                "-split-functions",
            ]
            Path(cmd[-1]).write_bytes(b"candidate")
        elif cmd[1] == "record":
            assert cmd[2:6] == ["-e", "cycles:u", "-j", "any,u"]
            assert cmd[-3:] == ["--", str(binary), "one argument"]
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"recording")
        elif cmd[1] == "stat":
            trial = cmd[cmd.index("--") + 1 :]
            scale = 2 if trial[0] == str(binary) else 1
            if trial != [shutil.which("true") or "/bin/true"]:
                assert trial[1:] == ["one argument"]
                trials.append(Path(trial[0]).read_bytes())
                assert kwargs["check"] is True
            Path(cmd[cmd.index("-o") + 1]).write_text(
                f"{100000 * scale};ns;duration_time;123;100.00;;\n"
                f"{400 * scale};;iTLB-load-misses:u;123;100.00;;\n"
                "<not supported>;;L1-icache-load-misses;0;100.00;;\n"
            )
        else:
            assert cmd[1] == "--version"
            return subprocess.CompletedProcess(cmd, 0, b"perf version 6.8")
        return subprocess.CompletedProcess(cmd, 0, b"")

    monkeypatch.setattr(optimize, "convert", convert)
    monkeypatch.setattr(subprocess, "run", fake)
    result = runner.invoke(
        app,
        [
            "optimize",
            str(binary),
            "-o",
            str(output),
            "--run",
            'a "one argument"',
            "--perf-bin",
            "./perf",
            "--llvm-bolt",
            "optimizer",
            "--workers",
            "8",
            "--verify",
            "--rounds",
            "2",
        ],
    )
    assert result.exit_code == 0, result.exception
    assert trials == [b"original", b"candidate", b"candidate", b"original"] * 2
    assert output.read_bytes() == b"candidate"
    report = json.loads(result.stdout)
    assert report["records"] == 7
    assert report["verification"]["speedup"] == 2.0
    assert report["verification"]["iTLB-load-misses"]["delta_percent"] == -50
    assert report["verification"]["L1-icache-load-misses"] is None


def test_failed_verification_preserves_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary, output, perf = tmp_path / "a", tmp_path / "b", tmp_path / "perf.data"
    binary.write_bytes(b"before")
    output.write_bytes(b"previous")
    perf.write_bytes(b"recording")
    commands = []

    def fake(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        commands.append(cmd)
        if cmd[0] == "optimizer":
            Path(cmd[-1]).write_bytes(b"bad")
        elif cmd[0] != str(binary):
            raise subprocess.CalledProcessError(11, cmd)
        return subprocess.CompletedProcess(cmd, 0, b"")

    def weights(source: Path, image: Path, dest: Path, workers: int) -> int:
        dest.write_bytes(b"no_lbr\n1 main 0 33\n")
        return 1

    monkeypatch.setattr(optimize, "convert", weights)
    monkeypatch.setattr(subprocess, "run", fake)
    args = [
        "optimize",
        str(binary),
        "--perf-data",
        str(perf),
        "--llvm-bolt",
        "optimizer",
        "--verify",
        "--no-pmu",
        "--run",
        "{binary} input",
        "-o",
    ]
    for path in (binary, perf, output):
        result = runner.invoke(app, [*args, str(path)])
        assert result.exit_code == 2, result.output
    assert len(commands) == 3
    assert commands[0][3:-2] == ["-reorder-functions=cdsort"]
    assert commands[1] == [str(binary), "input"]
    assert commands[2] == [commands[0][-1], "input"]
    assert not Path(commands[0][-1]).exists()
    assert binary.read_bytes() == b"before"
    assert perf.read_bytes() == b"recording"
    assert output.read_bytes() == b"previous"


def test_verify_scatter(tmp_path: Path) -> None:
    a, b = tmp_path / "a.phscope", tmp_path / "b.phscope"
    generate_synthetic_phscope(a, epochs=10, functions=64)
    generate_synthetic_phscope(b, epochs=10, functions=64, packed=True)
    result = runner.invoke(app, ["verify", str(a), str(b)])
    assert result.exit_code == 0, result.exception
    report = json.loads(result.stdout)
    assert report["mean_active_pages_4k"]["after"] == 1
    assert report["mean_scatter_ratio"]["delta_percent"] < 0
    before = a.rename(tmp_path / "before")
    after = b.rename(tmp_path / "after")
    result = runner.invoke(app, ["verify", str(before), str(after)])
    assert result.exit_code == 0 and json.loads(result.stdout) == report
    after.write_bytes(b"other")
    assert runner.invoke(app, ["verify", str(before), str(after)]).exit_code == 2


def test_real_rewrite_and_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = shutil.which("llvm-bolt") or shutil.which("llvm-bolt-19")
    if not tool:
        pytest.skip("llvm-bolt is not installed")
    binary, output, scope = tmp_path / "exe", tmp_path / "opt", tmp_path / "a.phscope"
    # Cross-link a freestanding ELF when the host cannot run Linux images.
    native = sys.platform == "linux"
    compiler = ["cc"]
    if not native:
        linker = shutil.which("ld.lld")
        if not linker or not shutil.which("clang"):
            pytest.fail("Cross-linking an ELF for llvm-bolt requires clang and ld.lld")
        compiler = [
            "clang",
            "--target=x86_64-linux-gnu",
            "-nostdlib",
            "-static",
            f"--ld-path={linker}",
            "-Wl,-e,main",
        ]
    subprocess.run(
        [*compiler, "-O2", "-Wl,--emit-relocs", "-x", "c", "-", "-o", binary],
        input=b"""/*++
    A volatile read forces a relocation in .text.
--*/
volatile int Value;

int
main(
    void
    )
{
    return Value;
}
""",
        check=True,
    )
    main = next(s for s in read_symbols(binary) if s.name == "main")
    trace = ScopeArtifact(
        [ModuleRecord(0, binary.stat().st_size, binary.name)],
        [FunctionRecord(main.va, main.size, 0, main.name)],
    )
    trace.append_epoch({0: 100})
    trace.write(scope)
    result = runner.invoke(
        app,
        [
            "optimize",
            str(binary),
            "-o",
            str(output),
            "--scope",
            str(scope),
            "--llvm-bolt",
            tool,
            *(["--verify", "--no-pmu"] if native else []),
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["records"] == 1
    assert output.read_bytes() != binary.read_bytes()
    if native:
        subprocess.run([output], check=True)

    if not native or platform.machine() == "x86_64":
        _check_taken_branches(tmp_path, monkeypatch, compiler, tool, native)


def _check_taken_branches(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    compiler: list[str],
    tool: str,
    native: bool,
) -> None:
    """A never-taken guard must not push the entire hot body into cold text."""
    binary, output, trace = root / "guard", root / "rewrite", root / "events"
    subprocess.run(
        [*compiler, "-Wl,--emit-relocs", "-x", "assembler", "-", "-o", binary],
        input=b""".text
.globl main
.type main,@function
main:
    xor %edi, %edi
    call Step
    ret
.size main, .-main
.globl Step
.type Step,@function
Step:
    test %edi, %edi
    js Failure
    mov %edi, %eax
    .rept 16
    add %edi, %eax
    .endr
    ret
.size Step, .-Step
.globl Failure
.type Failure,@function
Failure:
    ud2
.size Failure, .-Failure
.section .note.GNU-stack,"",@progbits
""",
        check=True,
    )
    symbols = read_symbols(binary)
    index = {s.name: i for i, s in enumerate(symbols)}
    main, step = index["main"], index["Step"]
    # Only the call and return were taken. The guard's fall-through
    # count must be inferred by the optimizer, without requiring a PMU.
    edge = struct.Struct("@IIIIQQ")
    edges = edge.pack(main, 2, step, 0, 100, 0)
    edges += edge.pack(step, symbols[step].size - 1, main, 7, 100, 0)
    trace.write_bytes(b"PERFILE2")
    monkeypatch.setattr(
        profiles, "_perf", lambda *args: profiles.Profile(symbols, (), edges)
    )
    result = runner.invoke(
        app,
        [
            "optimize",
            str(binary),
            "-o",
            str(output),
            "--perf-data",
            str(trace),
            "--llvm-bolt",
            tool,
        ],
    )
    assert result.exit_code == 0, result.output
    assert next(s.size for s in read_symbols(output) if s.name == "Step") >= 32
    if native:
        subprocess.run([output], check=True)


def test_hybrid_counters(tmp_path: Path) -> None:
    log = tmp_path / "stat"
    log.write_text(
        "31;;cpu_core/iTLB-load-misses/u;123;100.00;;\n"
        "12;;cpu_atom/iTLB-load-misses/u;123;100.00;;\n"
        "8;;cpu_core/L1-icache-load-misses/:u;123;100.00;;\n"
        "<not counted>;;cpu_atom/L1-icache-load-misses/u;0;0.00;;\n"
    )
    assert verify._counters(log) == {"iTLB-load-misses": 43, "L1-icache-load-misses": 8}
