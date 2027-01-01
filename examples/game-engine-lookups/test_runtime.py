# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise Windows runtime discovery without executing target code."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def fixture(machine):
    return b"MZ" + bytes(58) + struct.pack("<I4sH", 64, b"PE\0\0", machine)


def inspect_tables():
    module = Path(__file__).resolve().parent / "cmake" / "CheckDeviceDll.cmake"
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "inspect.cmake"
        script.write_text(
            r"""
cmake_minimum_required(VERSION 3.20)
include("${module}")
foreach(header IN ITEMS "Export Table:" "[Ordinal/Name Pointer] Table")
    string(CONCAT text
        "Import Tables:\n 9 ImportA\n\n${header}\r\n 1 Actual\r\n\r\n"
        "Delay Import Tables:\n 2 ImportB")
    ph_objdump_exports("${text}" exports)
    if(NOT exports MATCHES " Actual" OR exports MATCHES "Import")
        message(FATAL_ERROR "Wrong export section: ${exports}")
    endif()
endforeach()
ph_cudart_dependencies("  CUDART64_12.DLL\r\n  DLL Name: cudart64_13.dll\n" deps)
if(NOT deps STREQUAL "cudart64_12.dll;cudart64_13.dll")
    message(FATAL_ERROR "Wrong cudart imports: ${deps}")
endif()
ph_cudart_dependencies("  DLL Name: KERNEL32.dll\n" deps)
if(deps)
    message(FATAL_ERROR "Unexpected cudart import")
endif()
""",
            encoding="utf-8",
        )
        subprocess.run([sys.argv[1], f"-Dmodule={module.as_posix()}", "-P", script],
                       check=True)


def check_inspector_refresh():
    module = Path(__file__).resolve().parent / "cmake" / "CheckDeviceDll.cmake"
    with tempfile.TemporaryDirectory() as tmp:
        name = "dumpbin.exe" if sys.platform == "win32" else "dumpbin"
        folders = [Path(tmp) / part for part in ("first", "second")]
        for folder in folders:
            folder.mkdir()
            (folder / name).touch(mode=0o755)
        script = Path(tmp) / "refresh.cmake"
        script.write_text(r"""
cmake_minimum_required(VERSION 3.20)
set(CMAKE_FIND_REQUIRED TRUE)
set(ENV{PATH} "${first}")
include("${module}")
if(NOT _ph_shell_dumpbin STREQUAL "${first}/${name}")
    message(FATAL_ERROR "Expected first inspector, got ${_ph_shell_dumpbin}")
endif()
set(ENV{PATH} "${second}")
ph_find_inspectors()
if(NOT _ph_shell_dumpbin STREQUAL "${second}/${name}")
    message(FATAL_ERROR "Stale inspector: ${_ph_shell_dumpbin}")
endif()
if(NOT CMAKE_FIND_REQUIRED)
    message(FATAL_ERROR "Changed the caller's search policy")
endif()
""", encoding="utf-8")
        subprocess.run(
            [
                sys.argv[1],
                f"-Dmodule={module.as_posix()}",
                f"-Dname={name}",
                f"-Dfirst={folders[0].as_posix()}",
                f"-Dsecond={folders[1].as_posix()}",
                "-P",
                script,
            ],
            check=True,
        )


def check_plugin():
    module = Path(__file__).resolve().parent / "cmake" / "RequireDeviceDll.cmake"
    with tempfile.TemporaryDirectory() as tmp:
        dll = Path(tmp) / "plugin.dll"
        dll.write_bytes(fixture(0x8664))
        script = Path(tmp) / "plugin.cmake"
        script.write_text(r"""
cmake_minimum_required(VERSION 3.20)
# Provide dumpbin output without requiring Windows or loading a DLL.
set(configured_dumpbin "${CMAKE_COMMAND}")
set(CMAKE_OBJDUMP "host-only-objdump")
function(execute_process)
    cmake_parse_arguments(inspect "" "OUTPUT_VARIABLE;RESULT_VARIABLE" "" ${ARGN})
    if(fallback AND NOT "${fallback}" IN_LIST ARGN)
        set(${inspect_RESULT_VARIABLE} 1 PARENT_SCOPE)
        return()
    endif()
    set(${inspect_RESULT_VARIABLE} 0 PARENT_SCOPE)
    set(${inspect_OUTPUT_VARIABLE}
        "Dump of file [cudart64_11.dll/plugin.dll
         DLL Name: cudart64_12.dll
         Export Table:
         PhOnlineJitGetHashAbiVersion
         PhOnlineJitOpen PhOnlineJitClose PhOnlineJitCreateTable64Ex
         PhOnlineJitIndex64 PhOnlineJitGetTableMetrics PhOnlineJitCompileTable
         PhOnlineJitReleaseTable PhDownsizeKeys128 PhOnlineJitCreateTable128Ex
         PhOnlineJitGetDownsizePlan128 PhOnlineJitFind128 ${batch}
         PhOnlineJitCreateTableFromDeviceKeys64Ex
         PhOnlineJitCreateTableFromDeviceKeys128Ex
         PhOnlineJitGetCudaDeviceTable
         PhOnlineJitReleaseCudaTable" PARENT_SCOPE)
endfunction()
set(runtime_arch x64)
include("${module}")
if(check_core)
    require_core_exports("${DLL}")
endif()
""", encoding="utf-8")
        common = [
            sys.argv[1],
            f"-Dmodule={module.as_posix()}",
            f"-DDLL={dll.as_posix()}",
        ]
        tool = Path(tmp) / (
            "llvm-objdump.exe" if sys.platform == "win32" else "llvm-objdump"
        )
        tool.touch(mode=0o755)
        core = [
            *common,
            "-DCMAKE_FIND_REQUIRED=ON",
            "-Dcheck_core=ON",
            f"-Dfallback={tool.as_posix()}",
            f"-DCMAKE_PROGRAM_PATH={tool.parent.as_posix()}",
        ]
        subprocess.run([*core, "-Dbatch=PhOnlineJitFind128Batch", "-P", script],
                       check=True)
        stale = subprocess.run([*core, "-P", script], capture_output=True)
        if (
            not stale.returncode
            or b"Cannot verify online core exports" not in stale.stderr
        ):
            raise ValueError("accepted a core without the 128-bit batch export")
        subprocess.run([*common, "-Druntime_name=cudart64_12.dll", "-P", script],
                       check=True)
        result = subprocess.run(
            [*common, "-Druntime_name=cudart64_13.dll", "-P", script],
            capture_output=True)
        if not result.returncode or b"imports cudart64_12.dll" not in b" ".join(
                result.stderr.split()):
            raise ValueError("expected a mismatched CUDA plugin dependency rejection")


def check(arch, target, foreign):
    module = Path(__file__).resolve().parent / "cmake" / "GameRuntime.cmake"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        name = "cudart64_13.dll"
        toolkit = root / "tool kit"
        first = toolkit / arch / name
        first.parent.mkdir(parents=True)
        first.write_bytes(fixture(foreign))
        second = toolkit / name
        second.write_bytes(fixture(target))
        override = root / name
        override.write_bytes(fixture(target))
        script = root / "probe.cmake"
        script.write_text(
            'cmake_minimum_required(VERSION 3.20)\n'
            'include("${module}")\n'
            'if(test_windows_prefix)\n'
            '    set(CMAKE_HOST_WIN32 TRUE)\n'
            'endif()\n'
            # Model a missing DLL export on an otherwise correct target.
            'if(version)\n'
            '    game_cuda_exports("${version}" game_runtime_symbols)\n'
            'endif()\n'
            'function(ph_check_exports file result)\n'
            '    if(file STREQUAL stale AND missing IN_LIST ARGN)\n'
            '        set(${result} FALSE PARENT_SCOPE)\n'
            '    else()\n'
            '        set(${result} TRUE PARENT_SCOPE)\n'
            '    endif()\n'
            'endfunction()\n'
            'select_game_runtime("${name}" "${arch}" selected)\n'
            'if(NOT selected STREQUAL expected)\n'
            '    message(FATAL_ERROR "Wrong selection: ${selected}")\n'
            'endif()\n', encoding="utf-8")
        # Auto-discovery used to cache GAME_CUDART_DLL. A stale cache
        # entry must not become a user override on reconfiguration.
        common = [sys.argv[1], f"-Dmodule={module.as_posix()}", f"-Dname={name}",
                  f"-Darch={arch}", f"-DGAME_CUDART_DLL={first.as_posix()}"]
        for path, expected in [("", second), (override, override), (first, None)]:
            result = subprocess.run(
                [*common, f"-DCUDAToolkit_BIN_DIR={toolkit.as_posix()}",
                 "-DGAME_CUDART_OVERRIDE=" + (path.as_posix() if path else ""),
                 "-Dexpected=" + (expected.as_posix() if expected else ""),
                 "-P", script], capture_output=True)
            if expected is not None:
                result.check_returncode()
            elif (
                not result.returncode
                or b"GAME_CUDART_OVERRIDE must name" not in result.stderr
            ):
                raise ValueError("expected a foreign-runtime rejection")

        # Identical relative paths in two toolchain roots, wrong machine first.
        roots = [root / "first", root / "second"]
        for folder, machine in ((roots[0], foreign), (roots[1], target)):
            dll = folder / "bin" / arch / name
            dll.parent.mkdir(parents=True)
            dll.write_bytes(fixture(machine))
        # A usable plain-bin fallback must not hide an architecture-
        # specific file in a later root. Repeat with a rooted bin path.
        (roots[0] / "bin" / name).write_bytes(fixture(target))
        options = [*common, "-DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY",
                   "-DCMAKE_FIND_ROOT_PATH=" + ";".join(r.as_posix() for r in roots),
                   f"-Dexpected={dll.as_posix()}", "-P", script]
        for folder in ("/bin", (roots[0] / "bin").as_posix()):
            subprocess.run([options[0], f"-DCUDAToolkit_BIN_DIR={folder}",
                            *options[1:]], check=True)

        # A staging prefix must not hide an already rooted directory.
        # Even when that root doubles as a staging prefix, the other
        # root still supplies the preferred architecture-specific DLL.
        for prefix in ("/bin", roots[0].as_posix()):
            subprocess.run([options[0], f"-DCMAKE_STAGING_PREFIX={prefix}",
                            f"-DCUDAToolkit_BIN_DIR={roots[0].as_posix()}/bin",
                            *options[1:]], check=True)
        # A real staging path is searched directly, even in root-only mode.
        staged = [*common, f"-DCUDAToolkit_BIN_DIR={toolkit.as_posix()}",
                  "-DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY",
                  f"-DCMAKE_FIND_ROOT_PATH={roots[0].as_posix()}",
                  f"-Dexpected={second.as_posix()}"]
        for prefix in (toolkit.as_posix(), toolkit.as_posix() + "/"):
            subprocess.run([*staged, f"-DCMAKE_STAGING_PREFIX={prefix}",
                            "-P", script], check=True)

        # A different directory with the same folded name must not
        # let a host DLL bypass root-only discovery. Exercise Windows
        # prefix handling on case-sensitive build hosts too.
        alternate = root / "TOOL KIT"
        alternate.mkdir(exist_ok=True)
        alias = alternate.samefile(toolkit)
        if not alias or sys.platform == "win32":
            command = [*staged, "-Dtest_windows_prefix=ON",
                       f"-DCMAKE_STAGING_PREFIX={alternate.as_posix()}", "-P", script]
            if alias:
                subprocess.run(command, check=True)
            else:
                result = subprocess.run(command, capture_output=True)
                if not result.returncode:
                    raise ValueError("distinct staging directories were conflated")
                if b"Set GAME_CUDART_OVERRIDE" not in result.stderr:
                    raise RuntimeError(result.stderr.decode(errors="replace"))

        # The relative toolkit directory can itself start with the root.
        nested = roots[0] / roots[0].relative_to(roots[0].anchor) / "bin"
        nested.mkdir(parents=True)
        (nested / name).write_bytes(fixture(target))
        subprocess.run([*common, "-DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY",
                        f"-DCMAKE_FIND_ROOT_PATH={roots[0].as_posix()}",
                        f"-DCUDAToolkit_BIN_DIR={nested.as_posix()}",
                        f"-Dexpected={(nested / name).as_posix()}", "-P", script],
                       check=True)

        # Same architecture. Omit one symbol at a time and test the
        # SDK version on each side of its introduction.
        stale = roots[0] / "bin" / arch / name
        stale.write_bytes(fixture(target))
        for missing, before, after in [
            ("cudaMallocAsync", "11.1", "11.2"),
            ("cudaFreeAsync", "11.1", "11.2"),
            ("cudaStreamGetDevice", "12.7", "12.8"),
        ]:
            query = [*options[:-3], "-DCUDAToolkit_BIN_DIR=/bin",
                     f"-Dstale={stale.as_posix()}", f"-Dmissing={missing}"]
            for version, selected in [(before, stale), (after, dll)]:
                subprocess.run([*query, f"-Dversion={version}",
                                f"-Dexpected={selected.as_posix()}", "-P", script],
                               check=True)
            result = subprocess.run([*query, f"-Dversion={after}",
                                     f"-DGAME_CUDART_OVERRIDE={stale.as_posix()}",
                                     "-P", script], capture_output=True)
            if (
                not result.returncode
                or b"GAME_CUDART_OVERRIDE must name" not in result.stderr
            ):
                raise ValueError(f"expected rejection for missing {missing}")


if __name__ == "__main__":
    inspect_tables()
    check_inspector_refresh()
    check_plugin()
    check("arm64", 0xAA64, 0x8664)
    check("x64", 0x8664, 0xAA64)
