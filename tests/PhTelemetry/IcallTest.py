# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check ELF interposition and a genuine Clang-generated indirect profile."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("shim", type=Path)
    parser.add_argument("--sanitize")
    args = parser.parse_args()
    shim = args.shim.resolve()
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    clang = shutil.which("clang")
    if not clang:
        print("Missing clang")
        return 77
    profdata = subprocess.check_output(
        [clang, "-print-prog-name=llvm-profdata"], text=True
    ).strip()
    if not shutil.which(profdata):
        print("Missing llvm-profdata")
        return 77

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        cc = [clang, "-O2", "-pthread", "-I", str(root / "include")]
        runtime = ""
        if args.sanitize:
            # GCC shims already depend on a dynamic sanitizer. Do not link
            # Clang's incompatible static runtime into the same process.
            dynamic = subprocess.check_output(["readelf", "-d", shim], text=True)
            match = re.search(r"\[(lib[at]san\.so\.\d+)\]", dynamic)
            if match:
                runtime = match[1]
            else:
                cc.append("-fsanitize=" + args.sanitize)
        generate = ["-fprofile-generate", "-fprofile-update=atomic"]
        # Some distributions package Clang, compiler-rt and tools separately.
        probe = subprocess.run(
            [*cc, *generate, "-x", "c", "-", "-o", "probe"],
            input="int main(void) {return 0;}",
            cwd=work,
            text=True,
        )
        if probe.returncode:
            print("Clang profile or requested sanitizer runtime unavailable")
            return 77

        if runtime:
            probe = subprocess.run(
                [work / "probe"],
                text=True,
                cwd=work,
                env={**os.environ, "LD_PRELOAD": runtime},
            )
            if probe.returncode:
                print("Dynamic sanitizer cannot start in this environment")
                return 77

        source = here / "IcallPreload.c"
        subprocess.run(
            [*cc, "-DPH_ICALL_SINK", "-shared", "-fPIC", source, "-o", "sink.so"],
            cwd=work,
            check=True,
        )
        subprocess.run(
            [*cc, source, work / "sink.so", "-ldl", "-o", "preload"],
            cwd=work,
            check=True,
        )
        subprocess.run(
            [work / "preload"],
            cwd=work,
            env={**os.environ, "LD_PRELOAD": f"{runtime} {shim}".strip()},
            check=True,
        )

        subprocess.run(
            [
                *cc,
                *generate,
                here / "IcallTests.c",
                root / "src/PhTelemetry/IcallPgoAdapter.c",
                "-Wl,--wrap=__llvm_profile_instrument_target",
                shim,
                f"-Wl,-rpath,{shim.parent}",
                "-o",
                "workload",
            ],
            cwd=work,
            check=True,
        )
        subprocess.run(
            [work / "workload"],
            cwd=work,
            env={
                **os.environ,
                "LLVM_PROFILE_FILE": "output.profraw",
                "LD_PRELOAD": runtime,
            },
            check=True,
        )
        subprocess.run(
            [profdata, "merge", "-o", "profile", "output.profraw"],
            cwd=work,
            check=True,
        )
        report = subprocess.check_output(
            [profdata, "show", "--ic-targets", "--all-functions", "profile"],
            cwd=work,
            text=True,
        )
        for target, count in [("Increment", 60000), ("Decrement", 20000)]:
            if not re.search(rf"\[\s*0,\s*{target},\s*{count}\s*\]", report):
                raise RuntimeError(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
