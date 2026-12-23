# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Check XC7 memory mapping on the same unequal FastRange solve."""

import json
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def check_styles(yosys, module, work):
    for label, parameter in (("default", ""), ("block", "-set LUTRAM_MAX_ELEMENTS 0")):
        netlist = work / f"{label}.json"
        commands = [f"read_verilog -sv {module.name}"]
        if parameter:
            commands.append(f"chparam {parameter} {module.stem}")
        commands.extend([
            f"synth_xilinx -family xc7 -top {module.stem}",
            f'write_json "{netlist.as_posix()}"',
        ])
        subprocess.run([yosys, "-Q", "-q", "-p", "; ".join(commands)],
                       cwd=module.parent, check=True, timeout=300)
        cells = json.loads(netlist.read_text())["modules"][module.stem]["cells"]
        blocks = [name for name, cell in cells.items()
                  if cell["type"] in ("RAMB18E1", "RAMB36E1")]
        for rom in ("bank1_data", "bank2_data", "tag_rom"):
            expected = label == "block" or rom != "bank1_data"
            if any(rom in name for name in blocks) != expected:
                raise AssertionError(f"{label}: unexpected mapping of {rom}: {blocks}")


def main(create, yosys):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        keys = work / "Study.keys"
        values = sorted(random.Random(42).sample(range(2**32), 1280))
        keys.write_bytes(struct.pack("<1280I", *values))
        subprocess.run([
            create, keys, work, "Chm01", "MultiplyShiftRX", "And", "1",
            "--Quiet", "--SkipTestAfterCreate", "--RngSeed=12345",
            "--FastRangeBank1Ratio=0.44", "--FastRangeBank2Ratio=2.50",
            "--MaxNumberOfTableResizes=0",
        ], check=True, timeout=60)
        module, = work.glob("*/*.sv")
        check_styles(yosys, module, work)


if __name__ == "__main__":
    main(*sys.argv[1:])
