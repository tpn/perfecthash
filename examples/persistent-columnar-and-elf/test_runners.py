# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Configure-only regression test for native and runner-backed CTest entries."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def registrations(build, config):
    raw = subprocess.check_output(
        ["ctest", "--test-dir", build, "-C", config, "--show-only=json-v1"]
    )
    return {test["name"]: test for test in json.loads(raw)["tests"]}


def check(tests, names, disabled=False):
    if set(tests) != set(names):
        raise RuntimeError(f"Expected {names}, found {list(tests)}")
    for name, test in tests.items():
        off = any(p["name"] == "DISABLED" and p["value"]
                  for p in test["properties"])
        if off != disabled:
            raise RuntimeError(f"Unexpected disabled state for {name}")


def check_cufile(configure, source, build):
    # Configuration only. Never create fixture files in the source tree.
    for scratch in ("relative;cuFile path", ""):
        subprocess.run([*configure, "-G", "Ninja", "-B", build,
                        "-DCMAKE_BUILD_TYPE=Release",
                        "-DCMAKE_TEST_LAUNCHER=",
                        "-DCMAKE_CROSSCOMPILING_EMULATOR=",
                        "-DPH_WITH_CUDA=ON", "-DPH_WITH_CUFILE=ON",
                        f"-DPH_CUFILE_TEST_DIR={scratch}"], check=True)
        test = registrations(build, "Release")["dictionary.cufile"]
        expected = source / scratch if scratch else build
        if test["command"][-2:] != ["cufile", str(expected)]:
            raise RuntimeError(f"Unexpected fixture path {test['command']}")


def check_cuda_host(configure, root, native):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("--nvcc requires nvcc on PATH")
    # The Debug host link requires a library outside the default loader
    # paths. Its SONAME keeps the absolute file path out of DT_NEEDED.
    host = root / "cuda-host"
    subprocess.run(["c++", "-shared", "-fPIC", "-x", "c++", "-",
                    "-Wl,-soname,cuda-host.so", "-o", host.with_suffix(".so")],
                   input=b"int fixture;\n", check=True)
    # Only the CUDA host links get this dependency and the bad Release loader.
    host.write_text("""#!/bin/sh
for arg do
    if [ "$arg" = -Wl,--defsym=ph_rpath=1 ]; then
        set -- "$@" -Wl,--no-as-needed "$0.so"
        break
    elif [ "$arg" = -Wl,--defsym=ph_bad_loader=1 ]; then
        set -- "$@" -Wl,--dynamic-linker=/dev/null/no-loader
        break
    fi
done
exec c++ "$@"
""")
    host.chmod(0o700)
    build = root / "nvcc"
    env = dict(os.environ, CUDACXX=nvcc, CUDAHOSTCXX=str(host))
    subprocess.run([*configure, "-B", build, "-G", "Ninja Multi-Config",
                    "-DCMAKE_CONFIGURATION_TYPES=Debug;Release",
                    "-DCMAKE_TEST_LAUNCHER=",
                    "-DCMAKE_CROSSCOMPILING_EMULATOR=",
                    "-DPH_WITH_CUDA=ON", f"-DCMAKE_CUDA_COMPILER={nvcc}",
                    f"-DCMAKE_CUDA_HOST_COMPILER={host}",
                    "-DCMAKE_CUDA_STANDARD=03",
                    f"-DCMAKE_BUILD_RPATH={root};$<TARGET_FILE_DIR:dictionary>",
                    "-DCMAKE_EXE_LINKER_FLAGS_DEBUG=-Wl,--defsym=ph_rpath=1",
                    "-DCMAKE_EXE_LINKER_FLAGS_RELEASE=-Wl,--defsym=ph_bad_loader=1"],
                   env=env, check=True)
    check(registrations(build, "Debug"), [*native, "dictionary.probe"])
    check(registrations(build, "Release"), native)

    # A probe's temporary directory is not the reader's output directory.
    # A literal override must work even without target expressions.
    reconfigure = [*configure, "-B", build, "-DCMAKE_BUILD_RPATH=",
                   "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
                   "-DCMAKE_SKIP_BUILD_RPATH=ON",
                   "-DCMAKE_INSTALL_RPATH=$ORIGIN/../lib"]
    subprocess.run(reconfigure, env=env, check=True)
    check(registrations(build, "Debug"), native)
    subprocess.run([*reconfigure, f"-DPH_PROBE_RPATH={root}"], env=env, check=True)
    check(registrations(build, "Debug"), [*native, "dictionary.probe"])
    check(registrations(build, "Release"), native)
    subprocess.run([*reconfigure, "-DCMAKE_SKIP_RPATH=ON"], env=env, check=True)
    check(registrations(build, "Debug"), native)


def main(prefix, root, cufile, nvcc, cxx20):
    source = Path(__file__).resolve().parent
    configure = ["cmake", "-S", source, "-DPH_TEST_COLUMNAR=ON",
                 f"-DCMAKE_PREFIX_PATH={prefix}",
                 f"-DPython3_EXECUTABLE={sys.executable}"]
    # A valid ELF executable whose interpreter cannot be opened exercises
    # a failed launch without requiring a second architecture or toolchain.
    bad = "-Wl,--dynamic-linker=/dev/null/no-loader"
    native = ["dictionary.format", "dictionary.columnar"]
    single = root / "single"
    header = root / "requires17.hpp"
    header.write_text("#if __cplusplus < 201703L\n#error Need C++17\n#endif\n")
    subprocess.run([*configure, "-B", single, "-G", "Ninja",
                    "-DCMAKE_TEST_LAUNCHER=",
                    "-DCMAKE_CROSSCOMPILING_EMULATOR=",
                    "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CONFIGURATION_TYPES=Debug",
                    "-DCMAKE_BUILD_RPATH=$<TARGET_FILE_DIR:dictionary>",
                    f"-DPH_PROBE_RPATH={root}",
                    "-DCMAKE_CXX_STANDARD=14",
                    f'-DCMAKE_CXX_FLAGS_RELEASE=-include "{header}"',
                    f"-DCMAKE_REQUIRED_FLAGS={bad}",
                    f"-DCMAKE_CXX_FLAGS_DEBUG={bad}"], check=True)
    check(registrations(single, "Release"), native)

    if cxx20:
        # A compiler already defaulting to C++17 needs no extra flag to
        # meet the target minimum. Preserve a newer flag from the caller.
        newer = root / "newer"
        header.write_text("#if __cplusplus < 202002L\n#error Need C++20\n#endif\n")
        subprocess.run([*configure, "-B", newer, "-G", "Ninja",
                        "-DCMAKE_TEST_LAUNCHER=",
                        "-DCMAKE_CROSSCOMPILING_EMULATOR=",
                        "-DCMAKE_BUILD_TYPE=Release",
                        f'-DCMAKE_CXX_FLAGS_RELEASE=-std=c++20 -include "{header}"'],
                       check=True)
        check(registrations(newer, "Release"), native)

    runner = "$<$<CONFIG:Release>:/usr/bin/env>;$<$<CONFIG:Release>:CPU=max,sve=off>"
    for emulator, launcher in [(runner, ""), ("", runner)]:
        multi = root / ("emulator" if emulator else "launcher")
        subprocess.run([*configure, "-B", multi, "-G", "Ninja Multi-Config",
                        "-DCMAKE_CONFIGURATION_TYPES=Debug;Release;RelWithDebInfo",
                        "-DCMAKE_POLICY_DEFAULT_CMP0158=NEW",
                        f"-DCMAKE_CROSSCOMPILING_EMULATOR={emulator}",
                        f"-DCMAKE_TEST_LAUNCHER={launcher}",
                        f"-DCMAKE_EXE_LINKER_FLAGS_RELEASE={bad}",
                        f"-DCMAKE_CXX_FLAGS_RELWITHDEBINFO={bad}"], check=True)
        check(registrations(multi, "Debug"), native)
        name = "dictionary.format-emulated"
        release = registrations(multi, "Release")
        check(release, [name])
        command = release[name]["command"]
        if len(command) != 3 or command[:2] != ["/usr/bin/env", "CPU=max,sve=off"]:
            raise RuntimeError(f"Unexpected runner {command}")
        unavailable = registrations(multi, "RelWithDebInfo")
        check(unavailable, [name], disabled=True)
    if nvcc:
        check_cuda_host(configure, root, native)
    if cufile:
        check_cufile(configure, source, root / "cufile")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="Installed PerfectHash SDK prefix")
    parser.add_argument("--cufile", action="store_true",
                        help="Also check CUDA and cuFile test paths")
    parser.add_argument("--nvcc", action="store_true",
                        help="Also check a CUDA-only host launch failure with NVCC")
    parser.add_argument("--cxx20", action="store_true",
                        help="Check -std=c++20 with a C++17 or newer default")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        main(options.prefix.resolve(), Path(directory), options.cufile,
             options.nvcc, options.cxx20)
