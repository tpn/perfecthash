# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import errno
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from make_flows import keys


def test_graph():
    from check_bpf import check_graph

    def instruction(opcode, offset=0, immediate=0):
        return struct.pack("<BBhi", opcode, 0, offset, immediate)

    lookup = instruction(0x85, immediate=1)
    calls = lookup * 3
    end = instruction(0x95)
    check_graph(calls + end)
    for invalid in (calls + instruction(0x15, -1) + end,
                    calls + instruction(0x05, 7) + end,
                    calls + instruction(0x18),
                    lookup * 2 + instruction(0x85, immediate=2) + end):
        try:
            check_graph(invalid)
        except ValueError:
            continue
        raise ValueError("invalid instruction graph accepted")


def synthetic_rules():
    addresses = []
    flows = set()
    for i in range(1000):
        address, flow = keys(i)
        if len(flow) != 13 or flow[8:12] != address or flow[-1] not in (6, 17):
            raise ValueError("incorrect five-tuple layout")
        addresses.append(address)
        flows.add(flow)
    addresses.append(b"\xff" * 4)
    if len(flows) != 1000 or len(set(addresses)) != 1001 or bytes(4) not in addresses:
        raise ValueError("fixture must be unique and include both boundary keys")
    return b"".join(addresses)


def prepare_group(directory):
    # Prefer a supplementary group so a dropped setgid bit is observable.
    # BSD temporary directories can inherit a group we cannot use.
    primary = os.getegid()
    groups = [group for group in os.getgroups() if group != primary]
    for group in [*groups, primary]:
        try:
            os.chown(directory, -1, group)
            break
        except OSError as error:
            # A user namespace can expose unmapped supplementary IDs.
            if error.errno not in (errno.EACCES, errno.EPERM, errno.EINVAL):
                raise
    try:
        os.chmod(directory, 0o2700)
    except PermissionError:
        os.chmod(directory, 0o700)


def test_restrictive_mask():
    if os.name != "posix":
        return
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "rules"
        reference = Path(directory) / "reference"
        file = Path(directory) / "file"
        prepare_group(directory)
        original = os.umask(0o277)
        try:
            reference.mkdir()
            file.write_bytes(b"reference")
            generator = Path(__file__).with_name("make_flows.py")
            subprocess.run([sys.executable, "-B", generator, output, "--count", "1"],
                           check=True)
            if output.stat().st_mode != reference.stat().st_mode:
                raise ValueError("generator changed the directory mode")
            for name in ("ipv4.bin", "flows.bin", "host128.bin", "flow128.bin"):
                actual, expected = (output / name).stat(), file.stat()
                if (actual.st_mode != expected.st_mode
                        or actual.st_gid != expected.st_gid):
                    raise ValueError("generator changed the fixture mode or group")
        finally:
            os.umask(original)
            if output.exists():
                output.chmod(0o700)


def test_files():
    count = 4097
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "rules"
        subprocess.run([sys.executable, "-B", Path(__file__).with_name("make_flows.py"),
                        output, "--count", str(count)], check=True)
        # Fixed wire values catch source/destination swaps even if the
        # generator and keys() change together.
        records = (output / "flows.bin").read_bytes()
        for index, src, dst in ((0, 0x0A000000, 0xC0000201),
                                (1, 0x0A8990C0, 0xC0000202),
                                (16, 0x0ABD4A6F, 0xC0000211)):
            if struct.unpack_from(">II", records, 13 * index) != (src, dst):
                raise ValueError(f"incorrect addresses in record {index}")
        for column, name in enumerate(("ipv4.bin", "flows.bin")):
            expected = b"".join(keys(i)[column] for i in range(count))
            if (output / name).read_bytes() != expected:
                raise ValueError(f"unexpected records in {name}")
        hosts = (output / "host128.bin").read_bytes()
        tenants = (output / "flow128.bin").read_bytes()
        if len(hosts) != 16 * count or len(tenants) != 16 * count:
            raise ValueError("incorrect wide fixture length")
        for index, expected in ((0, "20010db800000000e220a8397b1dcdaf"),
                                (15, "20010db800000000875b9307abf55005"),
                                (16, "20010db8688990c05de186dcba779207")):
            if hosts[16 * index:16 * (index + 1)] != bytes.fromhex(expected):
                raise ValueError(f"incorrect IPv6 host in record {index}")
        for index in range(count):
            tenant = bytes(3) if index < 4096 else bytes.fromhex("8990c0")
            flow = records[13 * index:13 * (index + 1)]
            if tenants[16 * index:16 * (index + 1)] != tenant + flow:
                raise ValueError(f"incorrect tenant flow in record {index}")


if __name__ == "__main__":
    test_graph()
    synthetic_rules()
    test_files()
    test_restrictive_mask()
