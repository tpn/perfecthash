# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Audit an ABC-mapped, flattened synth_xilinx -family xc7 JSON netlist.

Write one row per capture pin or external output. Each metric is the
maximum over that pin's fan-in cone, independently of the other metrics.
This is a structural bound. Cell or routing delays require a timing tool.
"""

import csv
import json
import sys
from collections import Counter
from functools import lru_cache


def audit(module, stream):
    edges = {}
    sinks = []
    primitives = Counter()
    counts = Counter()
    labels = {}
    for name, net in module["netnames"].items():
        if not name.startswith("$"):
            for bit in net["bits"]:
                labels.setdefault(bit, name)

    for name, port in module["ports"].items():
        if port["direction"] == "output":
            sinks.extend((name, "OUT", bit) for bit in port["bits"])

    for name, cell in module["cells"].items():
        kind = cell["type"]
        counts[kind] += 1
        pins = cell["connections"]
        dirs = cell["port_directions"]
        params = cell["parameters"]
        outputs = [bit for p in pins if dirs[p] == "output" for bit in pins[p]]
        inputs = [(p, b) for p in pins if dirs[p] == "input"
                  for b in pins[p] if isinstance(b, int)]
        fanin = [b for p, b in inputs]
        if kind == "DSP48E1":
            regs = tuple(int(params[p], 2) for p in ("AREG", "BREG", "MREG", "PREG"))
            primitives[(kind, *regs)] += 1
            if (regs[2], regs[3]) != (1, 1):
                raise ValueError(f"Expected MREG=PREG=1 for {name}")
        elif kind.startswith("RAMB"):
            modes = tuple(int(params[p], 2) for p in (
                "DOA_REG", "DOB_REG", "READ_WIDTH_A", "READ_WIDTH_B",
                "WRITE_WIDTH_A", "WRITE_WIDTH_B"))
            enables = tuple(any(isinstance(b, int) for b in pins[p])
                            for p in ("WEA", "WEBWE"))
            primitives[(kind, params["RAM_MODE"], *modes, *enables)] += 1
        elif kind.startswith(("FD", "SRL")):
            pass
        elif kind.startswith("RAM"):
            # Distributed RAM writes are synchronous, reads are asynchronous.
            sinks.extend((name, p, b) for p, b in inputs)
            fanin = [b for p, b in inputs if p.startswith(("A", "DPRA"))]
            for bit in outputs:
                edges[bit] = (kind, fanin)
            continue
        elif kind.startswith(("LUT", "MUXF")) or kind in (
                "CARRY4", "INV", "IBUF", "OBUF", "BUFG"):
            # Conservatively include all four bits of each carry primitive.
            for bit in outputs:
                edges[bit] = (kind, fanin)
            continue
        else:
            raise ValueError(f"Missing timing boundary for {kind}")
        # FF, fixed-tap SRL, synchronous block RAM and registered DSP.
        sinks.extend((name, p, b) for p, b in inputs)
        if outputs and kind.startswith("FD"):
            labels[name] = labels.get(outputs[0], name)

    @lru_cache(None)
    def depth(bit):
        if bit not in edges:
            return (0, 0, 0, 0)
        kind, fanin = edges[bit]
        add = (kind.startswith("LUT"), kind.startswith("MUXF"),
               kind == "CARRY4", kind.startswith("RAM"))
        parents = [depth(b) for b in fanin] or [(0, 0, 0, 0)]
        return tuple(
            max(parent[i] for parent in parents) + inc
            for i, inc in enumerate(add)
        )

    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("endpoint", "pin", "bit", "LUT", "MUXF", "CARRY4", "LUTRAM"))
    for name, pin, bit in sinks:
        writer.writerow((labels.get(name, name), pin, bit, *depth(bit)))
    print(dict(sorted(counts.items())))
    for info, n in sorted(primitives.items()):
        print(n, *info)
    depths = [depth(b) for _, _, b in sinks]
    maxima = [max(row[i] for row in depths) for i in range(4)] if depths else []
    print("Max LUT/MUXF/CARRY4/LUTRAM", *maxima)


if __name__ == "__main__":
    with open(sys.argv[1]) as source:
        modules = json.load(source)["modules"]
    top, = (m for m in modules.values() if int(m["attributes"].get("top", "0"), 2))
    with open(sys.argv[2], "w", newline="") as output:
        audit(top, output)
