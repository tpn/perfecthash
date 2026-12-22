# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Boot a private diskless KVM guest with the locally built XDP fixtures."""

import argparse
import fcntl
import gzip
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from check_bpf import check_graph, snapshot_elf
from packet_cases import build_cases


def program(args, root, elf):
    # Only two map relocations are supported. Give each a stable tag
    # for the guest loader to replace with its own map descriptor.
    raw = root / "program"
    subprocess.run([args.objcopy, "--dump-section", f"xdp={raw}",
                    elf, root / "copy.o"], check=True)
    code = bytearray(raw.read_bytes())
    check_graph(code)
    listing = subprocess.check_output([args.objdump, "-r", elf], text=True)
    relocations = listing.split("RELOCATION RECORDS FOR [xdp]:\n", 1)[1].split("\n\n")[0]
    tags = {"Active": 1, "Counters": 2}
    for line in relocations.strip().splitlines()[1:]:
        address, kind, name = line.split()
        offset = int(address, 16)
        if (kind != "R_BPF_64_64" or offset % 8 or code[offset] != 0x18
                or code[offset + 1] > 10 or any(code[offset + 2:offset + 16])):
            raise ValueError(f"unsupported map relocation {line}")
        code[offset + 1] |= 0x10
        struct.pack_into("<i", code, offset + 4, tags.pop(name))
    if tags:
        raise ValueError("missing map relocation")
    raw.write_bytes(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("kernel", "object", "emit", "replay", "work"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--expect-release", help="exact guest release (default Linux 6.17.x)")
    parser.add_argument("--veth", type=Path, help="uncompressed veth.ko if modular")
    parser.add_argument("--objcopy", default="llvm-objcopy")
    parser.add_argument("--objdump", default="llvm-objdump")
    parser.add_argument("--cc", default="cc")
    parser.add_argument("--arch-include", type=Path, help="parent of asm/types.h")
    args = parser.parse_args()
    os.environ["PERFECT_HASH_PILOT_CUDA"] = "0"
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / ".guest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        verify(args)


def verify(args):
    source = Path(__file__).with_name("kernel_verify.c")
    with tempfile.TemporaryDirectory(dir=args.work) as directory:
        root = Path(directory)
        arch = ["-I", args.arch_include] if args.arch_include else []
        subprocess.run([args.cc, *arch, "-static", "-pthread", "-O2", "-std=gnu11",
                        "-Wall", "-Wextra", "-Werror", "-Wdeclaration-after-statement",
                        source, "-o", root / "init"], check=True)
        files = ["init", "program", "sys", "proc"]
        for name in ("sys", "proc"):
            (root / name).mkdir()
        if args.veth:
            shutil.copyfile(args.veth, root / "veth.ko")
            files.append("veth.ko")
        elf = snapshot_elf(args.object, root)
        program(args, root, elf)
        for name in build_cases([args.emit.resolve()], root):
            image, packets = f"{name}.map", f"{name}.packets"
            subprocess.run([args.replay.resolve(), elf, root / image,
                            root / packets, "--packets"], check=True)
            files.extend((image, packets))
        image = args.work / "initramfs.cpio.gz"
        archive = subprocess.check_output(["cpio", "-o", "-H", "newc", "--owner=0:0"],
                                          input="".join(f + "\n" for f in files).encode(),
                                          cwd=root)
        image.write_bytes(gzip.compress(archive))

    log = args.work / "serial.log"
    with log.open("wb") as stream:
        try:
            subprocess.run([
                "qemu-system-x86_64", "-enable-kvm", "-cpu", "host",
                "-smp", "4", "-m", "4096", "-kernel", args.kernel,
                "-initrd", image, "-nographic", "-no-reboot", "-nic", "none",
                "-monitor", "none", "-append",
                "console=ttyS0 panic=-1 quiet ph_xdp_guest=1 ipv6.disable=1",
            ], stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                timeout=120, check=True)
        finally:
            serial = log.read_text(errors="replace")
            print(serial, flush=True)
    records = [json.loads(line) for line in serial.splitlines() if line.startswith("{")]
    releases = [row["kernel"] for row in records if "kernel" in row]
    if len(releases) != 1 or not isinstance(releases[0], str):
        raise SystemExit("guest did not report exactly one kernel release")
    release = releases[0]
    if args.expect_release:
        if release != args.expect_release:
            raise SystemExit(f"expected {args.expect_release}, got {release}")
    elif not re.match(r"^6\.17(?:[.-]|$)", release):
        raise SystemExit(f"expected Linux 6.17, got {release}")
    snapshots = {row["snapshot"]: row for row in records if "snapshot" in row}
    tables = [row["table"] for row in records if "test_run" in row]
    attached = [row for row in records if row.get("veth0") == "XDP_FLAGS_DRV_MODE"]
    if ("\nXDP guest PASS\n" not in serial or not re.search(r"processed \d+ insns", serial)
            or tables != ["chm", "pilot", "dest", "ipv6", "flow"]
            or len(attached) != 2 or len(snapshots) != 5
            or snapshots["chm"]["seeds"] == snapshots["pilot"]["seeds"]
            or snapshots["chm"]["count"] == snapshots["pilot"]["count"]
            or not any(row.get("probe_pairs", 0) >= 256 for row in records)):
        raise SystemExit("guest did not complete kernel verification")


if __name__ == "__main__":
    main()
