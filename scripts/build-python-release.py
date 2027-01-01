#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

PACKAGE_DISTRIBUTION_NAME = "tpn-perfecthash"
PYPI_MAX_WHEEL_BYTES = 100_000_000
_VERSION_PATTERN = re.compile(
    r"^(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){1,3}(rc(0|[1-9][0-9]*))?$"
)


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def build_env(*, version: str, native_root: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PERFECTHASH_PYTHON_VERSION"] = version
    if native_root is None:
        env.pop("PERFECTHASH_PYTHON_NATIVE_ROOT", None)
    else:
        env["PERFECTHASH_PYTHON_NATIVE_ROOT"] = str(native_root.resolve())
    return env


def find_wheel(dist_dir: Path, version: str) -> Path:
    prefix = PACKAGE_DISTRIBUTION_NAME.replace("-", "_")
    matches = sorted(dist_dir.glob(f"{prefix}-{version}-*.whl"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {version} wheel in {dist_dir}, got {matches}")
    return matches[0]


def use_system_libxml2(wheel: Path) -> None:
    """Relink just the wheel's LLVM against the macOS XML runtime."""
    from ctypes import CDLL

    from delocate.tools import get_install_names, set_install_name
    from delocate.wheeltools import InWheel

    # Conda's libxml2 pulls in ICU and GNU libiconv. The system iconv
    # lacks the libiconv_* aliases, so switch at the XML boundary instead.
    # InWheel regenerates RECORD and set_install_name re-signs the Mach-O.
    system_xml = "/usr/lib/libxml2.2.dylib"
    with InWheel(str(wheel), str(wheel)):
        for llvm in Path.cwd().rglob("libLLVM*.dylib"):
            for name in get_install_names(llvm):
                if name != system_xml and Path(name).name.startswith("libxml2."):
                    set_install_name(llvm, name, system_xml)
                    # Resolve all imports now, including the manifest merger
                    # functions that normal JIT tests never exercise.
                    CDLL(str(llvm))


def repair_wheel(wheel: Path, dist_dir: Path, version: str) -> Path:
    arch = platform.machine()
    output = ["-w", str(dist_dir), str(wheel)]
    if sys.platform == "linux":
        tag = f"manylinux_2_28_{arch}"
        run(["auditwheel", "show", str(wheel)])
        run(
            [
                "auditwheel",
                "repair",
                "--plat",
                tag,
                "--only-plat",
                "--strip",
                *output,
            ]
        )
    elif sys.platform == "darwin":
        target = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
        if target not in {"14", "14.0", "14.0.0"}:
            raise SystemExit(
                "macOS release wheels require MACOSX_DEPLOYMENT_TARGET=14.0"
            )
        tag = f"macosx_14_0_{arch}"
        run(
            ["delocate-wheel", "--require-archs", arch, "--exclude", "libxml2", *output]
        )
        use_system_libxml2(find_wheel(dist_dir, version))
    elif sys.platform == "win32":
        tag = "win_amd64"
        # The wheel contains DLLs and standalone EXEs, no .pyd extension.
        run(
            [
                "delvewheel",
                "repair",
                "--ignore-existing",
                "--analyze-existing",
                "--analyze-existing-exes",
                "--no-diagnostic",
                *output,
            ]
        )
    else:
        raise SystemExit(f"Unsupported release platform: {sys.platform}")

    repaired = find_wheel(dist_dir, version)
    expected = f"py3-none-{tag}"
    with ZipFile(repaired) as archive:
        (metadata,) = (n for n in archive.namelist() if n.endswith(".dist-info/WHEEL"))
        tags = [
            line.removeprefix("Tag: ")
            for line in archive.read(metadata).decode().splitlines()
            if line.startswith("Tag: ")
        ]
    if not repaired.name.endswith(f"-{expected}.whl") or tags != [expected]:
        raise RuntimeError(f"Expected {expected}, got {repaired.name} with tags {tags}")
    wheel_bytes = repaired.stat().st_size
    if wheel_bytes > PYPI_MAX_WHEEL_BYTES:
        raise RuntimeError(
            f"Wheel {repaired.name} is {wheel_bytes:,} bytes, exceeding PyPI's "
            f"{PYPI_MAX_WHEEL_BYTES:,}-byte per-wheel limit"
        )

    if sys.platform == "linux":
        run(["auditwheel", "show", str(repaired)])
    elif sys.platform == "darwin":
        # delocate-listdeps omits system libraries and prints paths relative
        # to the wheel for vendored dependencies.
        dependencies = subprocess.check_output(
            ["delocate-listdeps", str(repaired)], text=True
        ).splitlines()
        if external := [path for path in dependencies if Path(path).is_absolute()]:
            raise RuntimeError(f"External wheel dependencies: {external}")
    return repaired


def smoke_test_wheel(
    *,
    wheel: Path,
    version: str,
    root_dir: Path,
    pytest: bool,
    expect_llvm: bool,
    expect_cuda: bool,
) -> None:
    with tempfile.TemporaryDirectory(prefix="perfecthash-wheel-smoke-") as temporary:
        venv_dir = Path(temporary) / "venv"
        python_exe = venv_dir / (
            "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
        )
        ph_exe = venv_dir / ("Scripts/ph.exe" if sys.platform == "win32" else "bin/ph")

        excluded = {
            "PH_WASM_CORE_PATH",
            "PH_WASM_NODE",
            "PYTHONHOME",
            "PYTHONOPTIMIZE",
            "PYTHONPATH",
            "CONDA_PREFIX",
            "LD_LIBRARY_PATH",
        }
        smoke_env = {
            key: value
            for key, value in os.environ.items()
            if key not in excluded and not key.startswith(("PERFECTHASH_", "DYLD_"))
        }
        smoke_env["PERFECT_HASH_PILOT_CUDA"] = "0"

        def smoke(*args: str | Path) -> None:
            run([str(arg) for arg in args], env=smoke_env)

        smoke(sys.executable, "-m", "venv", venv_dir)
        smoke(python_exe, "-m", "pip", "install", wheel)
        if sys.platform == "win32":
            # The native LLVM loader also searches PATH. Hide build tools
            # so a missing DLL cannot be supplied by the runner.
            windows = Path(smoke_env["SYSTEMROOT"])
            smoke_env["PATH"] = os.pathsep.join(
                map(str, (python_exe.parent, windows / "System32", windows))
            )
        smoke(
            python_exe,
            "-c",
            f"import perfecthash; assert perfecthash.__version__ == {version!r}",
        )
        for name in ("ph", PACKAGE_DISTRIBUTION_NAME, "perfecthash"):
            executable = ph_exe.with_name(name + ph_exe.suffix)
            output = subprocess.check_output(
                [executable, "--version"], env=smoke_env, text=True
            )
            if output.strip() != f"ph {version}":
                raise RuntimeError(f"Unexpected {name} --version: {output!r}")
        smoke(ph_exe, "--help")
        for command in ("dev", "docs"):
            result = subprocess.run(
                [ph_exe, command, "--help"], env=smoke_env, capture_output=True
            )
            if result.returncode != 2:
                raise RuntimeError(f"Expected an unknown command for ph {command}")
        smoke(
            ph_exe,
            "create",
            root_dir / "keys" / "HologramWorld-31016.keys",
            "out",
            "--hash-function",
            "MultiplyShiftR",
            "--dry-run",
        )
        expected_core = root_dir / "docs/guide/assets/wasm/perfecthash-core.wasm"
        if not expected_core.is_file():
            expected_core = root_dir / "python/perfecthash/_wasm/perfecthash-core.wasm"
        smoke(
            python_exe,
            "-c",
            """
import subprocess
import sys
from array import array
from pathlib import Path
from perfecthash import build_table
from perfecthash.c_cli import find_default_create_binary_path, _augment_subprocess_env
from perfecthash.discovery import package_native_root
core = package_native_root().with_name("_wasm") / "perfecthash-core.wasm"
assert core.read_bytes().startswith(b"\\x00asm"), core
assert core.read_bytes() == Path(sys.argv[2]).read_bytes(), core
binary = find_default_create_binary_path()
assert binary and binary.is_relative_to(package_native_root())
# With no arguments the native CLI prints usage and returns an error code.
result = subprocess.run(
    [binary], env=_augment_subprocess_env(), capture_output=True, timeout=60
)
# PH_E_CONTEXT_TABLE_CREATE_INVALID_NUM_ARGS. POSIX keeps the low byte.
assert result.returncode == (0xE0040349 if sys.platform == "win32" else 0x49), result
assert b"PerfectHashCreate.exe Usage:" in result.stdout + result.stderr, result
keys = array("I", range(1, 34))
out = array("I", [0]) * len(keys)
with build_table(keys, preserve_order=True, backend="rawdog_jit") as table:
    assert table.library_path.is_relative_to(package_native_root())
    table.index_many(keys, out=out)
    assert list(out) == list(range(len(keys)))
    assert table.lookup_exact_many([1, 34]) == [0, 0xffffffff]
if sys.argv[1] == "1":
    assert any(package_native_root().glob("*/*PerfectHashLLVM.*"))
    with build_table(keys, backend="llvm_jit", vector_width=1) as table:
        assert table.library_path.is_relative_to(package_native_root())
        assert table.index_many([1]) == [table.index(1)]
if sys.argv[3] == "1":
    import ctypes
    import os
    from perfecthash.online import jit as jit_mod
    cuda_plugins = [
        p for p in package_native_root().glob("*/*PerfectHashCuda.*")
        if p.suffix.lower() in {".dll", ".so", ".dylib"}
    ]
    assert cuda_plugins, f"Missing PerfectHashCuda plugin under {package_native_root()}"
    # PerfectHashCuda must load cleanly and export all required V4 graph
    # and CompactPilot entry points even on machines with no NVIDIA driver.
    plugin = ctypes.CDLL(str(cuda_plugins[0]))
    for symbol in (
        "PhCudaBuildPilotMphf",
        "GraphCuAddKeysV4",
        "GraphCuIsAcyclicV4",
        "GraphCuAssignV4",
        "GraphCuVerifyV4",
        "GraphCuAssignedCoverageV4",
    ):
        assert getattr(plugin, symbol, None) is not None, (
            f"Missing {symbol} in {cuda_plugins[0]}"
        )
    with build_table(keys, algorithm="pilot_mphf") as pilot_cpu:
        assert len(set(pilot_cpu.index_many(keys))) == len(keys)
    # Verify online CUDA dispatch is compiled in and returns either S_OK
    # (when a compatible GPU is visible) or an explicit missing-driver /
    # driver-API status (never PH_E_NOT_IMPLEMENTED or a plugin load error).
    lib, _ = jit_mod._load_jit_library()
    ctx = jit_mod._ContextPointer()
    tbl = jit_mod._TablePointer()
    assert lib.PhOnlineJitOpen(ctypes.byref(ctx)) == 0
    try:
        raw_keys = (ctypes.c_uint32 * 4)(1, 3, 7, 15)
        flags = jit_mod._PhOnlineJitCreateFlags(CudaSolve=1)
        hr_cuda = lib.PhOnlineJitCreateTable32Ex(
            ctx, 1, raw_keys, 4, ctypes.byref(flags), ctypes.byref(tbl)
        )
        if tbl.value:
            lib.PhOnlineJitReleaseTable(tbl)
            tbl = jit_mod._TablePointer()
        assert (hr_cuda & 0xFFFFFFFF) in {
            0x00000000,
            0xE0040396,
            0xE0040398,
        }, hex(hr_cuda & 0xFFFFFFFF)
    finally:
        lib.PhOnlineJitClose(ctx)
    probe_env = os.environ.copy()
    probe_env["PERFECT_HASH_PILOT_CUDA"] = "1"
    probe_env["CUDA_VISIBLE_DEVICES"] = "-1"
    import tempfile
    with tempfile.TemporaryDirectory() as competing_dir:
        # Place an invalid competing PerfectHashCuda file on the dynamic
        # search path to verify the wheel prefers its sibling plugin.
        (Path(competing_dir) / cuda_plugins[0].name).write_bytes(b"stale")
        if sys.platform == "win32":
            probe_env["PATH"] = (
                competing_dir + os.pathsep + probe_env.get("PATH", "")
            )
        else:
            probe_env["LD_LIBRARY_PATH"] = competing_dir
        probe_code = chr(10).join(
            (
                "from perfecthash import build_table",
                "try:",
                "    build_table([1, 3, 7, 15], algorithm='pilot_mphf')",
                "except RuntimeError as exc:",
                "    msg = str(exc)",
                "    codes = ('0xE0040398', '0xE0040396', '0xE00403FE')",
                "    assert any(c in msg for c in codes), exc",
                "else:",
                "    raise AssertionError('Expected CUDA driver/device error')",
            )
        )
        subprocess.run(
            [sys.executable, "-c", probe_code],
            env=probe_env,
            check=True,
            timeout=30,
        )
""",
            "1" if expect_llvm else "0",
            expected_core,
            "1" if expect_cuda else "0",
        )
        if sys.platform == "linux":
            # Exercise opt-in native telemetry through the wheel's CLI.
            keys = Path(temporary) / "First.keys"
            keys.write_bytes(struct.pack("<64I", *range(1, 128, 2)))
            if shutil.which("node", path=smoke_env.get("PATH")):
                # CompactPilot requires the packaged core, so the Python
                # fallback cannot mask an incompatible WebAssembly module.
                smoke(
                    ph_exe,
                    "wasm",
                    "pack",
                    keys,
                    "--algorithm",
                    "compact_pilot",
                    "-o",
                    Path(temporary) / "First.phwasm",
                )
            output = Path(temporary) / "out"
            report = Path(temporary) / "results.jsonl"
            subprocess.run(
                [
                    ph_exe,
                    "create",
                    keys,
                    output,
                    "--hash-function",
                    "MultiplyShiftR",
                    "--maximum-concurrency",
                    "1",
                    "--binary-only",
                    "--skip-test-after-create",
                    "--json-output",
                    report,
                ],
                env=smoke_env,
                check=True,
                timeout=30,
            )
            with report.open(encoding="utf-8") as stream:
                (row,) = map(json.loads, stream)
            if (
                row["table_create_result"] != "S_OK"
                or row["solution_found"] is not True
            ):
                raise RuntimeError(f"Unexpected CLI result: {row}")

            # The 33 adjacent pairs require 33 separating bits. Implicit
            # downsizing cannot make this a 32-bit solver input.
            wide = Path(temporary) / "Powers.txt"
            wide.write_text("".join(f"{1 << i}\n" for i in range(34)), encoding="ascii")
            smoke(
                ph_exe,
                "create",
                wide,
                Path(temporary) / "wide",
                "--maximum-concurrency",
                "1",
            )

        if pytest:
            smoke(python_exe, "-m", "pip", "install", "pytest", "numpy")
            smoke(
                python_exe,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                root_dir / "python" / "tests",
            )


def release_version(value: str) -> str:
    version = re.sub(r"-rc\.?([0-9]+)$", r"rc\1", value.removeprefix("v"))
    if not _VERSION_PATTERN.fullmatch(version):
        raise argparse.ArgumentTypeError(
            "expected a numeric --version such as v1.0.0 or v1.0.0rc0"
        )
    return version


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, type=release_version)
    parser.add_argument("--dist-dir", required=True, type=Path)
    parser.add_argument("--native-root", type=Path)
    parser.add_argument(
        "--build-sdist",
        action="store_true",
        help="Also build a source distribution.",
    )
    parser.add_argument(
        "--repair-wheel",
        action="store_true",
        help="Repair native dependencies and verify release tags.",
    )
    parser.add_argument(
        "--smoke-test-wheel",
        action="store_true",
        help="Install the built wheel in a clean venv and smoke-test it.",
    )
    parser.add_argument(
        "--pytest-wheel",
        action="store_true",
        help="Also run the Python suite in the wheel smoke-test venv.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root_dir = Path(__file__).resolve().parents[1]
    version = args.version
    dist_dir = args.dist_dir.resolve()
    dist_dir.mkdir(parents=True, exist_ok=True)

    env = build_env(version=version, native_root=args.native_root)

    expect_llvm = args.native_root is not None and any(
        path.suffix.lower() in {".dll", ".so", ".dylib"}
        for path in args.native_root.glob("*/*PerfectHashLLVM.*")
    )
    expect_cuda = args.native_root is not None and any(
        path.suffix.lower() in {".dll", ".so", ".dylib"}
        for path in args.native_root.glob("*/*PerfectHashCuda.*")
    )

    # Keep intermediate host-tagged wheels out of artifact upload globs.
    with tempfile.TemporaryDirectory(prefix="perfecthash-wheel-") as temporary:
        output = Path(temporary) if args.repair_wheel else dist_dir
        run(
            [sys.executable, "-m", "build", "--wheel", "--outdir", str(output)],
            env=env,
        )
        wheel = find_wheel(output, version)
        if args.repair_wheel:
            wheel = repair_wheel(wheel, dist_dir, version)

    if args.build_sdist:
        run(
            [sys.executable, "-m", "build", "--sdist", "--outdir", str(dist_dir)],
            env=env,
        )

    print(f"Built wheel: {wheel}")
    if args.smoke_test_wheel or args.pytest_wheel:
        smoke_test_wheel(
            wheel=wheel,
            version=version,
            root_dir=root_dir,
            pytest=args.pytest_wheel,
            expect_llvm=expect_llvm,
            expect_cuda=expect_cuda,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
