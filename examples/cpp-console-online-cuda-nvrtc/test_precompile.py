#!/usr/bin/env python3
# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Exercise offline assembly, cross-table reuse and package rejection on a GPU."""

import csv
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path


def run(*args, error=None, offline=False):
    env = dict(os.environ)
    if offline:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    result = subprocess.run(args, text=True, capture_output=True, env=env)
    if error is not None:
        messages = (error,) if isinstance(error, str) else error
        if result.returncode == 0 or not any(
            text in result.stderr for text in messages
        ):
            raise RuntimeError(f"Expected {error!r} for {args}, got {result}")
    elif result.returncode:
        raise RuntimeError(f"{args} failed: {result.stderr}")
    return result.stdout


def check(bench, assembler, folder):
    source = folder / "lookup.ptx"
    package = folder / "lookup.phcubin"

    def write_package(data):
        tmp_root = os.path.realpath(folder)
        target = os.path.realpath(package)
        if os.path.commonpath([tmp_root, target]) != tmp_root:
            raise ValueError("Package fixture outside test directory")
        Path(target).write_bytes(data)

    executable = [bench, "--iterations", "1", "--warmup", "0", "--build-threads", "1"]
    emit = [
        *executable,
        "--compile-mode",
        "rawdog-ptx-reusable",
        "--source-out",
        source,
    ]
    load = [*executable, "--compile-mode", "rawdog-cubin", "--cubin", package]

    # Keep the extraction plan fixed and change the CHM seeds. For CompactPilot
    # change the number of keys and use mixed probes to exercise OrderedKeys.
    hits = folder / "keys.bin"
    mixed = folder / "mixed.bin"
    hits.write_bytes(b"0000aaaa0000bbbb0000cccc")
    mixed.write_bytes(b"0000bbbb0000dddd0000aaaa0000bbbb")
    offline_args = [
        *executable,
        "--compile-mode",
        "rawdog-ptx-reusable",
        "--emit-only-sm",
        "80",
        "--compact-pilot",
        "--keys-file",
        hits,
        "--probe-keys-file",
        mixed,
    ]
    for keys in (hits, mixed):
        before = keys.read_bytes()
        for kind in ("direct", "symlink", "hardlink"):
            output = keys if kind == "direct" else folder / kind
            try:
                if kind == "symlink":
                    output.symlink_to(keys.name)
                elif kind == "hardlink":
                    os.link(keys, output)
            except OSError as error:
                print(f"{kind} check unavailable ({error})")
                continue
            run(
                *offline_args,
                "--source-out",
                output,
                offline=True,
                error="--source-out must",
            )
            if keys.read_bytes() != before:
                raise RuntimeError(f"Offline emission changed {keys} through {kind}")
            if output != keys:
                output.unlink()
    pending = folder / "pending.bin"
    run(*offline_args[:-1], str(folder) + "/./pending.bin", "--source-out", pending,
        offline=True, error="--source-out must")
    if pending.exists():
        raise RuntimeError("Offline emission created the reserved probe file")
    dangling = folder / "pending-link"
    try:
        dangling.symlink_to(pending.name)
    except OSError as error:
        print(f"Dangling symlink check unavailable ({error})")
    else:
        for probe, output in ((pending, dangling), (dangling, pending)):
            run(*offline_args[:-1], probe, "--source-out", output, offline=True,
                error="--source-out must")
            if pending.exists():
                raise RuntimeError(
                    "Offline emission followed an alias to the probe file"
                )
    if sys.platform.startswith("linux") and Path("/dev/stdout").is_symlink():
        text = run(*offline_args, "--source-out", "/dev/stdout", offline=True)
        if ".target sm_80" not in text:
            raise RuntimeError("Expected PTX on the output pipe")
    if os.name == "posix" and os.geteuid() != 0:
        private = folder / "private"
        private.mkdir()
        probe = private / "probe.bin"
        probe.write_bytes(mixed.read_bytes())
        link = folder / "probe-link"
        try:
            os.link(probe, link)
        except OSError as error:
            print(f"Private probe link check unavailable ({error})")
        else:
            private.chmod(0)
            try:
                if not os.access(private, os.X_OK):
                    run(*offline_args[:-1], probe, "--source-out", link, offline=True,
                        error="Cannot inspect input for --source-out")
                    if link.read_bytes() != mixed.read_bytes():
                        raise RuntimeError("Offline emission changed a protected probe")
            finally:
                private.chmod(0o700)
    for pilot in (False, True):
        if pilot:
            common = ["--compact-pilot", "--lookup-mode", "smem", "--keys-file", hits,
                      "--probe-keys-file", mixed]
            first, second = common, [*common, "--max-keys", "2"]
        else:
            common = ["--synthetic-keys", "4096", "--probe-count", "8193"]
            first, second = (
                [*common, "--rng-seed", "42"],
                [*common, "--rng-seed", "215"],
            )
        row, = csv.DictReader(run(*emit, *first, "--csv-header").splitlines())
        sm = row["arch"].split("_")[1]
        original = source.read_bytes()
        if f".target sm_{sm}\n".encode() not in original:
            print("SDK lacks a native target for the visible GPU")
            return 77
        # Offline emission must preserve membership without opening a probe
        # file or materializing a synthetic probe stream.
        offline = second.copy()
        if pilot:
            offline[offline.index("--probe-keys-file") + 1] = folder / "absent.bin"
        else:
            offline[offline.index("--probe-count") + 1] = str(
                (2 * sys.maxsize + 1) // 8
            )
        run(*emit, *offline, "--emit-only-sm", sm, offline=True)
        if original != source.read_bytes():
            raise RuntimeError("Compatible tables produced different PTX")

        command = [sys.executable, Path(__file__).with_name("precompile.py"), source,
                   "-o", package, "--ptxas", assembler]
        if not pilot:
            try:
                os.link(source, package)
            except OSError as error:
                print(f"Hard-link check unavailable ({error})")
            else:
                run(*command, error="Choose different paths for source and output")
                if source.read_bytes() != original:
                    raise RuntimeError(
                        "Precompilation overwrote its source through a hard link"
                    )
                package.unlink()
        assembled = subprocess.run(command, text=True, capture_output=True)
        if assembled.returncode:
            if (f"Value 'sm_{sm}' is not defined" in assembled.stderr or
                    "Unsupported .version" in assembled.stderr):
                print(assembled.stderr)
                return 77
            raise RuntimeError(assembled.stderr)
        if not pilot and os.name == "posix":
            # Rebuild through a relative symlink where supported. A more
            # permissive umask must not widen an existing package's mode.
            alias = folder / "alias"
            try:
                alias.symlink_to(package.name)
            except OSError as error:
                print(f"Symlink check unavailable ({error})")
                alias = package
            write_package(b"old")
            package.chmod(0o600)
            previous = os.umask(0o022)
            try:
                run(*command[:3], "-o", alias, "--ptxas", assembler)
            finally:
                os.umask(previous)
            if alias != package and not alias.is_symlink():
                raise RuntimeError("Precompilation removed the output symlink")
            if package.stat().st_mode & 0o777 != 0o600:
                raise RuntimeError("Precompilation changed the package permissions")
        for flags in (first, second):
            (row,) = csv.DictReader(
                run(*load, *flags, "--threads", "64", "--csv-header").splitlines()
            )
            if (row["mode"] != "rawdog-cubin" or float(row["compile_ms"]) or
                    float(row["link_ms"]) or not int(row["index_span"])):
                raise RuntimeError(f"Unexpected benchmark result: {row}")
        run(*load, *second, "--items-per-thread", "2", error="does not match")

    valid = package.read_bytes()
    def repack(ptx, image):
        payload = ptx + image
        return (
            struct.pack(
                "<8sIII", b"PHCUBIN1", len(ptx), len(image), zlib.crc32(payload)
            )
            + payload
        )

    # Preserve the exact PTX and a valid checksum but substitute a real
    # cubin for another SM. A compatible binary can load, in which case
    # the benchmark must reject its binary version before launch.
    if int(sm) > 80:
        alternate = sm[:-1] + "0" if sm[-1] != "0" else "80"
        run(*emit, *second, "--emit-only-sm", alternate, offline=True)
        run(*command)
        native = package.read_bytes()[20 + source.stat().st_size:]
        write_package(repack(original, native))
        run(*load, *second, error=("Precompiled kernel SM does not match the device",
                                   "CUDA_ERROR_NO_BINARY_FOR_GPU"))

    # Exercise the PTX equality and ELF magic checks independently of CRC.
    other = "80" if sm != "80" else "86"
    wrong_sm = original.replace(
        f".target sm_{sm}".encode(), f".target sm_{other}".encode()
    )
    for data, message in [
        (b"", "Expected a cubin package"),
        (valid[:-1], "Invalid cubin package length"),
        (valid + b"\0", "Invalid cubin package length"),
        (valid[:8] + b"\xff" * 8 + valid[16:], "Invalid cubin package length"),
        (repack(original, original), "Missing native cubin"),
        (repack(wrong_sm, valid[20 + len(original):]), "does not match"),
        (valid[:-1] + bytes([valid[-1] ^ 1]), "Corrupt cubin package"),
    ]:
        write_package(data)
        run(*load, *second, error=message)
    package.unlink()
    run(*load, *second, error="Cannot open --cubin")
    return 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        sys.exit(check(sys.argv[1], sys.argv[2], Path(directory)))
