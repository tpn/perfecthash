# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Check the known-member LUT6 generator, slot order and registered RTL."""

import argparse
import json
import random
import struct
import subprocess
import tempfile
from pathlib import Path

KNOWN = "--known-members-only"
FILES = ["input.keys", "index.sv", "slots.txt"]
TOP = "PerfectHashLut6Index"

BENCH = r"""
module LUT6 #(parameter logic [63:0] INIT = 0)
    (output wire O, input wire I0, I1, I2, I3, I4, I5);
    assign O = INIT[{I5, I4, I3, I2, I1, I0}];
endmodule

module MUXF7(output wire O, input wire I0, I1, S);
    assign O = S ? I1 : I0;
endmodule

module MUXF8(output wire O, input wire I0, I1, S);
    assign O = S ? I1 : I0;
endmodule

module tb;
    localparam integer N = @COUNT@;
    logic clk = 0, reset, valid_in;
    logic [31:0] key_in;
    wire valid_out;
    wire [31:0] index_out;
    logic [63:0] vectors [0:N-1];
    logic pending;
    logic [31:0] expected;

    PerfectHashLut6Index dut(.*);

    task automatic tick(input bit clear, active, input logic [63:0] pair);
        reset = clear;
        valid_in = active;
        key_in = pair[63:32];
        #1 clk = 1;
        #1;
        if (valid_out !== (!clear && pending))
            $fatal(1, "incorrect valid_out after edge at %t", $time);
        if (valid_out && index_out !== expected)
            $fatal(1, "slot %d, expected %d at %t", index_out, expected, $time);
        pending = !clear && active;
        expected = pair[31:0];
        clk = 0;
    endtask

    initial begin
        $readmemh("vectors.hex", vectors);
        tick(1, 0, 0);
        tick(0, 1, vectors[0]);
        tick(0, 1, vectors[1]);
        reset = 1;
        #1;
        if (valid_out !== 1'b1) $fatal(1, "reset before rising edge");
        tick(1, 1, vectors[2]);
        tick(0, 0, 0);
        for (int i = 0; i < N; i++) begin
            if (i % 7 == 3) tick(0, 0, 0);
            tick(0, 1, vectors[i]);
        end
        tick(0, 0, 0);
        tick(0, 0, 0);
        $finish;
    end
endmodule
"""


def pack(keys):
    return struct.pack(f"<{len(keys)}I", *keys)


def check_rejections(binary):
    def reject(data, *options, existing=None):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / FILES[0]).write_bytes(data)
            if existing:
                (root / existing).write_bytes(b"keep")
            result = subprocess.run([binary, *options, *FILES], cwd=root,
                                    capture_output=True, timeout=30)
            if result.returncode != 1:
                raise AssertionError((options, len(data), existing, result))
            for output in FILES[1:]:
                path = root / output
                if output == existing:
                    if path.read_bytes() != b"keep":
                        raise AssertionError(f"overwrote {output}")
                elif path.exists():
                    raise AssertionError(f"left partial {output}")

    with tempfile.TemporaryDirectory() as work:
        missing = subprocess.run([binary, KNOWN, *FILES], cwd=work,
                                 capture_output=True, timeout=30)
        if missing.returncode != 1 or b"input.keys" not in missing.stderr:
            raise AssertionError("expected a diagnostic naming the missing file")

    valid = pack([0x80000000, 0])
    reject(valid)
    for options in (["--unknown"], ["--seed"], ["--seed", "1x"],
                    ["--seed", "-1"], ["--seed", "4294967296"]):
        reject(valid, KNOWN, *options)
    for data in (b"", pack([1]), valid + b"x", pack([1, 2, 3]),
                 pack([3, 1, 2, 1]), pack(range(16384))):
        reject(data, KNOWN)
    for output in FILES[1:]:
        reject(valid, KNOWN, existing=output)


def simulate(verilator, root, keys, slots):
    vectors = "".join(
        f"{key:08x}{slots[i]:08x}\n" for i, key in enumerate(keys)
    )
    (root / "vectors.hex").write_text(vectors, encoding="ascii")
    bench = BENCH.replace("@COUNT@", str(len(keys)))
    (root / "tb.sv").write_text(bench, encoding="ascii")
    subprocess.run([verilator, "--binary", "--timing", "-j", "2",
                    "--top-module", "tb", "index.sv", "tb.sv"],
                   cwd=root, check=True, timeout=120)
    subprocess.run([root / "obj_dir" / "Vtb"], cwd=root, check=True, timeout=30)


def synthesize(yosys, root):
    script = ("read_verilog -sv index.sv; "
              f"synth_xilinx -family xc7 -flatten -noiopad -noclkbuf -top {TOP}; "
              "check -assert; write_json mapped.json")
    subprocess.run([yosys, "-q", "-p", script], cwd=root, check=True, timeout=120)
    design = json.loads((root / "mapped.json").read_text(encoding="utf-8"))
    module = design["modules"][TOP]
    cells = {cell["type"] for cell in module["cells"].values()}
    if module.get("memories") or any(
            name.startswith(("RAM", "URAM", "DSP", "ROM", "$mem"))
            for name in cells):
        raise AssertionError(f"unexpected memory or DSP in {cells}")
    if not any(c.startswith("LUT") for c in cells):
        raise AssertionError(f"missing LUTs in {cells}")


def check_case(args, keys, *options):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        (root / FILES[0]).write_bytes(pack(keys))
        subprocess.run([args.binary, KNOWN, *options, *FILES],
                       cwd=root, check=True, timeout=60)
        source = (root / FILES[1]).read_text(encoding="ascii")
        if TOP not in source:
            raise AssertionError("missing LUT6 top module")
        if len(keys) == 512 and "MUXF7 " not in source:
            raise AssertionError("search fixture did not exercise hard muxes")
        lines = (root / FILES[2]).read_text(encoding="ascii").splitlines()
        if not all(line.isdecimal() for line in lines):
            raise AssertionError("expected one decimal slot per line")
        slots = [int(line) for line in lines]
        if sorted(slots) != list(range(len(keys))):
            raise AssertionError("slots are not a permutation")
        if args.verilator:
            simulate(args.verilator, root, keys, slots)
        if args.yosys:
            synthesize(args.yosys, root)
        return {key: slots[i] for i, key in enumerate(keys)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--verilator")
    parser.add_argument("--yosys")
    args = parser.parse_args()
    args.binary = args.binary.absolute()
    if not (args.verilator or args.yosys):
        check_rejections(args.binary)
        check_case(args, [0x80000000, 0], "--seed", "4294967295")
        check_case(args, range(8191, -1, -1))
        # No balanced bit and too few varying bits for either solver.
        sparse = [4, 0, 1, 2]
        if check_case(args, sparse) != check_case(args, sparse, "--fallback-only"):
            raise AssertionError("automatic fallback changed the permutation")

    # The larger case exercises the prefix mux tree. Keep fallback small.
    keys = [0xffffffff, 0, 0x80000000]
    keys.extend(random.Random(220).sample(range(1, 0x80000000), 509))
    normal = check_case(args, keys)
    if not (args.verilator or args.yosys):
        if check_case(args, keys, "--seed", "220") != normal:
            raise AssertionError("default seed did not reproduce the slot map")
        if check_case(args, keys, "--seed", "221") == normal:
            raise AssertionError("search ignored the seed")

        # After four wire splits, each six-bit projection puts more
        # than half of each one-hot group in the same cell.
        rows = [0] + [1 << bit for bit in range(15)]
        skewed = [(row << 4) | group for group in range(16) for row in rows]
        check_case(args, skewed)
        # Exercise the wider search schedule above 1024 members.
        check_case(args, random.Random(220).sample(range(1 << 30), 2048))

    fallback = keys[:64]
    mapping = check_case(args, fallback, "--fallback-only", "--seed", "221")
    if not (args.verilator or args.yosys):
        # Wire and median decisions are invariant to input order.
        reordered = check_case(args, fallback[::-1], "--fallback-only")
        if reordered != mapping:
            raise AssertionError("slot file does not follow input order")


if __name__ == "__main__":
    main()
