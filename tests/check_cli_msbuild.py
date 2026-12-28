# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Build the generated Release x64 solution through the native --Compile path."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if not shutil.which("msbuild.exe"):
    print("MSBuild is not on PATH")
    sys.exit(77)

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
            subprocess.run(
                [
                    "msbuild",
                    solution.name,
                    "/nologo",
                    "/t:Rebuild",
                    "/p:Configuration=Release;Platform=x64",
                ],
                cwd=solution.parent,
            )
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
