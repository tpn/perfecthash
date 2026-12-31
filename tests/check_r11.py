# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Check the R11 image, its dense index and both lanes of the RTL."""

import argparse
import os
import random
import re
import struct
import subprocess
import tempfile
from pathlib import Path

SLOTS = 32768
MAX_KEYS = 32440
MASK64 = (1 << 64) - 1


def mix(value):
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9 & MASK64
    value = (value ^ (value >> 27)) * 0x94d049bb133111eb & MASK64
    return value ^ (value >> 31)


def weights(pilot):
    word = mix((4 * pilot + 1) * 0x9e3779b97f4a7c15 & MASK64)
    return bytes(byte or 1 for byte in word.to_bytes(8, "little"))


def raw_slot(h, pilots, table):
    high = h >> 32
    square = high * high >> 32
    skew = square - (square >> 2) + (high >> 2)
    pilot = pilots[skew * len(pilots) >> 32]
    lanes = ((h ^ (h << 32)) & MASK64).to_bytes(8, "little")
    row = table[pilot]
    products = [lane * row[i] for i, lane in enumerate(lanes)]
    dot = pilot + sum(products[:4]) + (sum(products[4:]) << 11)
    return (dot * 0x9e3779b1 & 0xffffffff) >> 17


def read_rom(root, name, bits, count, depth=None):
    path = root / f"R11{name}.hex"
    lines = path.read_text(encoding="ascii").splitlines()
    if depth is None:
        depth = 1 << (count - 1).bit_length()
    digits = (bits + 3) // 4
    word = re.compile(rf"[0-9a-fA-F]{{{digits}}}")
    if len(lines) != depth or not all(map(word.fullmatch, lines)):
        raise AssertionError(f"expected {depth} hex words in {path.name}")
    values = [int(line, 16) for line in lines]
    if max(values) >= (1 << bits) or any(values[count:]):
        raise AssertionError(f"invalid width or padding in {path.name}")
    return values[:count]


def check_image(root, keys):
    count = len(keys)
    buckets = count if count < 64 else (10 * count + 35) // 36
    config = (root / "R11Config.svh").read_text(encoding="ascii")
    defines = dict(re.findall(r"^`define\s+PH_R11_(\w+)\s+(\S+)", config, re.M))
    if (int(defines["VERSION"]) != 1 or int(defines["COUNT"]) != count or
            int(defines["BUCKETS"]) != buckets or
            not re.fullmatch(r"64'h[0-9a-fA-F]{16}", defines["SEED"])):
        raise AssertionError(f"incorrect R11 config {defines}")
    seed = int(defines["SEED"][4:], 16)
    pilots = read_rom(root, "Pilots", 8, buckets)
    remap = read_rom(root, "Remap", 15, SLOTS - count)
    stored = read_rom(root, "Keys", 32, count, SLOTS)
    table = [weights(p) for p in range(256)]
    if read_rom(root, "Weights", 64, 256) != [
            int.from_bytes(row, "little") for row in table]:
        raise AssertionError("incorrect R11 weight ROM")
    if max(remap) >= count:
        raise AssertionError("out-of-range remap")
    if "module R11" not in (root / "R11.sv").read_text(encoding="ascii"):
        raise AssertionError("missing R11 top module")

    indexes = {}
    for key in keys:
        slot = raw_slot(mix(key ^ seed), pilots, table)
        index = slot if slot < count else remap[slot - count]
        if stored[index] != key:
            raise AssertionError(f"key {key:#x} missing at index {index}")
        indexes[key] = index
    if sorted(indexes.values()) != list(range(count)):
        raise AssertionError("indexes are not a permutation")
    return seed, indexes


BENCH = r"""
module tb;
    localparam int N = @COUNT@;
    logic Clock = 0, Reset;
    logic [1:0] ValidIn;
    logic [127:0] Hash;
    logic [63:0] Keys;
    wire [1:0] ValidOut;
    wire [31:0] Indexes;
    logic [111:0] Vectors [0:N-1];
    logic [11:0][1:0] Valid;
    logic [11:0][31:0] Expected;

    R11 DUT(.*);

    task automatic Tick(input bit Clear, input logic [1:0] Active,
                        input logic [111:0] A, B);
        Reset = Clear;
        ValidIn = Active;
        Hash = {B[111:48], A[111:48]};
        Keys = {B[47:16], A[47:16]};
        #1 Clock = 1;
        #1;
        if (ValidOut !== (Clear ? 2'b00 : Valid[11]))
            $fatal(1, "incorrect ValidOut at %t", $time);
        for (int Lane = 0; Lane < 2; Lane++) begin
            if (ValidOut[Lane] &&
                Indexes[Lane*16+:16] !== Expected[11][Lane*16+:16])
                $fatal(1, "incorrect index on lane %d at %t", Lane, $time);
        end
        Valid = Clear ? '0 : {Valid[10:0], Active};
        Expected = {Expected[10:0], B[15:0], A[15:0]};
        Clock = 0;
    endtask

    initial begin
        $readmemh("vectors.hex", Vectors);
        Tick(1, 0, 0, 0);
        repeat (13) Tick(0, 3, Vectors[0], Vectors[1]);
        Reset = 1;
        #1;
        if (ValidOut !== 2'b11) $fatal(1, "asynchronous reset");
        Tick(1, 3, Vectors[0], Vectors[1]);
        for (int I = 0; I < N; I++) begin
            if (I % 7 == 0) Tick(0, 1, Vectors[I], 0);
            if (I % 9 == 0) Tick(0, 2, 0, Vectors[I]);
            if (I % 11 == 0) Tick(0, 0, 0, 0);
            Tick(0, 3, Vectors[I], Vectors[N-1-I]);
        end
        repeat (13) Tick(0, 0, 0, 0);
        $finish;
    end
endmodule
"""


def simulate(verilator, root, seed, indexes):
    # Every member and every miss crosses both lanes, in opposite orders.
    vectors = dict(indexes)
    for key in (0, *range(0x80000001, 0x80000101)):
        vectors.setdefault(key, 0xffff)
    with (root / "vectors.hex").open("w", encoding="ascii") as stream:
        for key, index in vectors.items():
            stream.write(f"{mix(key ^ seed):016x}{key:08x}{index:04x}\n")
    bench = BENCH.replace("@COUNT@", str(len(vectors)))
    (root / "tb.sv").write_text(bench, encoding="ascii")
    subprocess.run([verilator, "--binary", "--timing", "-j", "2",
                    "--top-module", "tb", "R11.sv", "tb.sv"],
                   cwd=root, check=True, timeout=120)
    subprocess.run([root / "obj_dir" / "Vtb"], cwd=root, check=True, timeout=30)


def pack(keys):
    return struct.pack(f"<{len(keys)}I", *keys)


def check_rejections(args):
    def reject(data, *options, existing=False, dest="image", preexec_fn=None):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            output = root / dest
            if data is not None:
                (root / "input.keys").write_bytes(data)
            if existing:
                output.mkdir()
                (output / "R11.sv").write_bytes(b"keep")
            command = [args.binary, "input.keys", dest, *options]
            result = subprocess.run(command, cwd=root, capture_output=True,
                                    preexec_fn=preexec_fn, timeout=30)
            if data is None and b"input.keys" not in result.stderr:
                raise AssertionError("missing input filename")
            if result.returncode != 1 or not result.stderr:
                raise AssertionError(result)
            if "--cuda" in options and b"cuda" not in result.stderr.lower():
                raise AssertionError("missing unsupported CUDA diagnostic")
            if existing:
                marker = output / "R11.sv"
                if (list(output.iterdir()) != [marker] or
                        marker.read_bytes() != b"keep"):
                    raise AssertionError("modified an existing image")
            elif output.exists():
                raise AssertionError("left a partial image")

    for data in (None, b"", pack([0]) + b"x", pack([2, 0, 2]),
                 pack(range(MAX_KEYS + 1))):
        reject(data)
    valid = pack([0xffffffff, 0])
    reject(valid, "--unknown")
    reject(valid, dest="--cuda")
    reject(valid, existing=True)
    if os.name == "posix":
        import resource
        import signal

        def limit_file_size():
            # The pilot ROM fits. Writing the remap ROM must fail.
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024))

        reject(valid, preexec_fn=limit_file_size)
    if args.no_cuda:
        reject(valid, "--cuda")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--verilator")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-cuda", action="store_true")
    mode.add_argument("--cuda", type=Path, metavar="DEVICE_TEST")
    args = parser.parse_args()
    args.binary = args.binary.absolute()
    if args.cuda:
        # The device test reports 77 when the CUDA runtime has no device.
        status = subprocess.run([args.cuda.absolute()], timeout=120).returncode
        if status:
            raise SystemExit(77 if status == 77 else 1)
    if not (args.verilator or args.cuda):
        check_rejections(args)
    keys = [0xffffffff, 0, 0x80000000]
    keys.extend(random.Random(218).sample(range(1, 0x80000000), MAX_KEYS - 3))
    for count in ((1, MAX_KEYS) if args.verilator else (1, 63, 64, MAX_KEYS)):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "input.keys").write_bytes(pack(keys[:count]))
            command = [args.binary, "input.keys", "image"]
            if args.cuda:
                command.append("--cuda")
            subprocess.run(command, cwd=root, check=True, timeout=60)
            image = root / "image"
            seed, indexes = check_image(image, keys[:count])
            if args.verilator:
                simulate(args.verilator, image, seed, indexes)


if __name__ == "__main__":
    main()
