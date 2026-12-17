# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Configure-only regression test for native and runner-backed CTest entries."""

import json
from pathlib import Path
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


def main(prefix, root):
    source = Path(__file__).resolve().parent
    configure = ["cmake", "-S", source, "-DPH_TEST_COLUMNAR=ON",
                 f"-DCMAKE_PREFIX_PATH={prefix}",
                 f"-DPython3_EXECUTABLE={sys.executable}"]
    # A valid ELF executable whose interpreter cannot be opened exercises
    # a failed launch without requiring a second architecture or toolchain.
    bad = "-Wl,--dynamic-linker=/dev/null/no-loader"
    native = ["dictionary.format", "dictionary.columnar"]
    single, multi = root / "single", root / "multi"
    subprocess.run([*configure, "-B", single, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CONFIGURATION_TYPES=Debug",
                    f"-DCMAKE_CXX_FLAGS_DEBUG={bad}"], check=True)
    check(registrations(single, "Release"), native)

    runner = "$<$<CONFIG:Release>:/usr/bin/env>;$<$<CONFIG:Release>:CPU=max,sve=off>"
    subprocess.run([*configure, "-B", multi, "-G", "Ninja Multi-Config",
                    "-DCMAKE_CONFIGURATION_TYPES=Debug;Release;RelWithDebInfo",
                    "-DCMAKE_POLICY_DEFAULT_CMP0158=NEW",
                    f"-DCMAKE_CROSSCOMPILING_EMULATOR={runner}",
                    f"-DCMAKE_CXX_FLAGS_RELEASE={bad}",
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


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: test_runners.py <SDK prefix>")
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        main(Path(sys.argv[1]).resolve(), Path(directory))
