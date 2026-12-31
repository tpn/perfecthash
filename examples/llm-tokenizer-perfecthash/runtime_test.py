# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Exercise Windows runtime selection without executing any target binaries."""

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def fixture(machine):
    return b"MZ" + bytes(58) + struct.pack("<I4sH", 64, b"PE\0\0", machine)


def check(arch, target, foreign):
    stage = Path(__file__).resolve().with_name("StageSolverRuntime.cmake")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # The temporary project has no compiler. In particular an exported
        # relative CMAKE_TOOLCHAIN_FILE belongs to the parent source tree.
        env = {k: v for k, v in os.environ.items() if not k.startswith("CMAKE_")}
        name = "cudart64_12.dll"
        for directory in ("out", "stale", "valid tools", "bin"):
            (root / directory).mkdir()
        solver = root / "solver.dll"
        solver.touch()
        (root / name).write_bytes(fixture(foreign))
        (root / "bin" / name).write_bytes(fixture(target))
        (root / "bin" / arch).mkdir()
        (root / "bin" / arch / name).write_bytes(fixture(foreign))
        second = root / "other" / "bin" / arch
        second.mkdir(parents=True)
        (second / name).write_bytes(fixture(target))
        discover = root / "discover.cmake"
        discover.write_text(
            'cmake_minimum_required(VERSION 3.20)\n'
            'include("${source}/RuntimeMachine.cmake")\n'
            'set(CMAKE_FIND_ROOT_PATH "${CMAKE_CURRENT_SOURCE_DIR}")\n'
            'set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)\n'
            'set(CUDAToolkit_BIN_DIR /bin)\n'
            'find_toolkit_runtime("${name}" "${arch}" selected)\n'
            'if(NOT selected STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/bin/${name}")\n'
            '    message(FATAL_ERROR "Wrong toolkit runtime: ${selected}")\n'
            'endif()\n'
            'if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.25)\n'
            '    list(APPEND CMAKE_FIND_ROOT_PATH '
            '"${CMAKE_CURRENT_SOURCE_DIR}/other")\n'
            '    find_toolkit_runtime("${name}" "${arch}" selected)\n'
            '    if(NOT selected STREQUAL '
            '"${CMAKE_CURRENT_SOURCE_DIR}/other/bin/${arch}/${name}")\n'
            '        message(FATAL_ERROR "Wrong secondary runtime: ${selected}")\n'
            '    endif()\n'
            'endif()\n'
        )
        subprocess.run(
            [sys.argv[1], f"-Dsource={stage.parent}", f"-Darch={arch}",
             f"-Dname={name}", "-P", str(discover)], cwd=root, env=env, check=True,
        )
        # Generate and run the actual custom command. The inspector is
        # present on PATH only at configure time.
        tools = root / "configured["
        tools.mkdir()
        dumpbin = tools / "dumpbin"
        dumpbin.write_text(f"#!/bin/sh\nprintf 'Imports\\n  {name}\\n'\n")
        dumpbin.chmod(0o700)
        (root / "CMakeLists.txt").write_text(
            'cmake_minimum_required(VERSION 3.20)\n'
            'project(staging NONE)\n'
            'include("${source}/RuntimeMachine.cmake")\n'
            'add_custom_target(stage ALL)\n'
            'stage_solver_runtime(stage "${solver}" "${out}" "${arch}"\n'
            '    cudart64_13.dll "${toolkit}/cudart64_13.dll")\n'
        )
        subprocess.run(
            [*sys.argv[1:], "-S", ".", "-B", "build", f"-Dsource={stage.parent}",
             f"-Dsolver={solver}", f"-Dout={root / 'out'}", f"-Darch={arch}",
             f"-Dtoolkit={root / 'bin'}"], cwd=root,
            env=dict(env, PATH=f"{tools}:{env.get('PATH', os.defpath)}"),
            check=True,
        )
        subprocess.run([sys.argv[1], "--build", "build"], cwd=root,
                       env=env, check=True)
        staged = root / "out" / name
        if staged.read_bytes() != fixture(target):
            raise RuntimeError("Generated build failed to stage the solver runtime")
        staged.unlink()

        for folder, command in [
            ("stale", "exit 1"),
            ("valid tools", f"printf 'Imports\\n  DLL Name: {name}\\n'"),
        ]:
            inspector = root / folder / "objdump"
            inspector.write_text("#!/bin/sh\n" + command + "\n")
            inspector.chmod(0o700)
        # Splitting the POSIX path at a semicolon would let this directory
        # shadow the real DLL, even though it is absent from PATH.
        shadow = root / "shadow["
        shadow.mkdir()
        (shadow / name).write_bytes(fixture(target) + b"wrong directory")
        for tools, runtime in [("valid tools", "bin"),
                               ("tools;inspect[", "bin;runtime]")]:
            if tools != "valid tools":
                (root / "valid tools").rename(root / tools)
                (root / "bin").rename(root / runtime)
            search = f"stale:odd[:{tools}:odd]:vendor;shadow[:{runtime}"
            subprocess.run(
                [sys.argv[1], f"-Dsolver={solver}", f"-Dout={root / 'out'}",
                 "-Dtoolkit=dir[", f"-Darch={arch}", "-Dstartup=cudart64_13.dll",
                 "-P", str(stage)], cwd=root, env=dict(env, PATH=search),
                check=True,
            )
            staged = root / "out" / name
            if staged.read_bytes() != fixture(target):
                raise RuntimeError("Selected a runtime for the wrong machine")
            staged.unlink()

        # A leading POSIX separator names the working directory. Only
        # that directory contains a compatible DLL on this search path.
        cwd = root / "work"
        cwd.mkdir()
        (cwd / name).write_bytes(fixture(target))
        subprocess.run(
            [sys.argv[1], f"-Dsolver={solver}", f"-Dout={root / 'out'}",
             f"-Darch={arch}", "-Dstartup=cudart64_13.dll", "-P", str(stage)],
            cwd=cwd, env=dict(env, PATH=f":{root / tools}"), check=True,
        )
        if staged.read_bytes() != fixture(target):
            raise RuntimeError("Missing working-directory runtime")


if __name__ == "__main__":
    check("x64", 0x8664, 0xAA64)
    check("arm64", 0xAA64, 0x8664)
