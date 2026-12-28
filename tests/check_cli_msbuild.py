# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Build the generated Release x64 solution through the native --Compile path."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def missing_tool(reason):
    # The Windows jobs run in a developer shell and must exercise --Compile.
    print(reason)
    sys.exit(1 if os.environ.get("GITHUB_ACTIONS") else 77)


msbuild = shutil.which("msbuild.exe")
if not msbuild:
    missing_tool("MSBuild is not on PATH")

exe, fixture, mode = sys.argv[1:]
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    keys = root / "keys" / "Demo.keys"
    keys.parent.mkdir()
    shutil.copyfile(fixture, keys)
    output = root / "out"
    output.mkdir()
    source = keys if mode == "create" else keys.parent
    result = subprocess.run(
        [
            exe,
            source,
            output,
            "Chm01",
            "MultiplyShiftR",
            "And",
            "1",
            "--KeySizeInBytes=4",
            "--TableElements=131072",
            "--Rng=Philox43210",
            "--RngSeed=0",
            "--MaxSolveAttempts=128",
            "--DisableCsvOutputFile",
            "--Compile",
        ],
        cwd=root,
    )
    if result.returncode:
        # The CLI runs MSBuild with /noconlog. Replay for compiler diagnostics.
        for solution in output.glob("*/*.sln"):
            replay = subprocess.run(
                [
                    msbuild,
                    solution.name,
                    "/nologo",
                    "/t:Rebuild",
                    "/p:Configuration=Release;Platform=x64",
                ],
                cwd=solution.parent,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            sys.stdout.buffer.write(replay.stdout)
            # A newer IDE may build the CLI without the generated projects'
            # v143 toolset. Let MSBuild resolve side-by-side installations.
            if any(
                b"MSB8020" in line and b"v143" in line
                for line in replay.stdout.splitlines()
            ):
                missing_tool("MSBuild cannot find the v143 build tools")
        result.check_returncode()

    props = (output / "CompiledPerfectHash.props").read_text(encoding="utf-8")
    for setting in ("<TreatWarningAsError>true", "<WarningLevel>EnableAllWarnings"):
        if setting not in props:
            raise AssertionError(f"Missing generated setting: {setting}")

    release = output / "x64" / "Release"
    for pattern in ("*.dll", "*.lib", "BenchmarkIndex_*.exe", "BenchmarkFull_*.exe"):
        if not any(release.glob(pattern)):
            raise AssertionError(f"Missing {pattern} in {release}")
    (test,) = release.glob("Test_*.exe")
    subprocess.run([test], cwd=release, check=True)
