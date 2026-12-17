# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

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
    end = instruction(0x95)
    for invalid in (lookup + instruction(0x15, -1) + end,
                    lookup + instruction(0x05, 7) + end,
                    lookup + instruction(0x18),
                    instruction(0x85, immediate=2) + end):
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


def test_restrictive_mask():
    if os.name != "posix":
        return
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "rules"
        reference = Path(directory) / "reference"
        file = Path(directory) / "file"
        original = os.umask(0o277)
        try:
            reference.mkdir()
            file.write_bytes(b"reference")
            subprocess.run([sys.executable, "-B", Path(__file__).with_name("make_flows.py"),
                            output, "--count", "1"], check=True)
            if output.stat().st_mode != reference.stat().st_mode:
                raise ValueError("generator changed the directory mode")
            for name in ("ipv4.bin", "flows.bin"):
                if (output / name).stat().st_mode != file.stat().st_mode:
                    raise ValueError("generator changed the fixture mode")
        finally:
            os.umask(original)
            if output.exists():
                output.chmod(0o700)


def test_files():
    count = 17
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


if __name__ == "__main__":
    test_graph()
    synthetic_rules()
    test_files()
    test_restrictive_mask()
