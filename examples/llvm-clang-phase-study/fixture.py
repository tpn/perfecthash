#!/usr/bin/env python3
# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

"""Generate two passes through six phases with shared and private hot keys."""

import argparse
import json
import random
import struct
from collections import Counter
from pathlib import Path

PHASES = (
    "clang::Lexer",
    "clang::Sema",
    "clang::CodeGen::CodeGenFunction",
    "llvm::InstCombinerImpl",
    "llvm::SelectionDAG",
    "llvm::MCStreamer",
)


def fixture(directory):
    directory.mkdir(parents=True, exist_ok=True)
    randomizer = random.Random(19)
    keys = sorted(i * 16 + 5 for i in randomizer.sample(range(1, 2**23), 65536))
    symbols = {}
    for i, key in enumerate(keys):
        group = (
            PHASES[(i - 128) // 2048]
            if 128 <= i < 128 + 2048 * len(PHASES)
            else "Support"
        )
        symbols[key] = f"{group}::Visit{i}()"
    (directory / "image.keys").write_bytes(struct.pack("<65536I", *keys))
    (directory / "symbols.json").write_text(json.dumps(symbols), encoding="utf-8")

    trace = directory / "events.bin"
    counts_file = directory / "epochs.bin"
    with trace.open("wb") as events, counts_file.open("wb") as epochs:
        epochs.write(struct.pack("<8sII", b"PHEPOCH1", len(keys), 10))
        for step in range(25):
            first = 128 + ((step - int(step > 12)) // 2 % len(PHASES)) * 2048
            # Include a zero-traffic epoch between passes and a partial tail.
            indices = []
            if step != 12:
                for j in range(4096):
                    if j % 8 == 0:
                        indices.append(randomizer.randrange(128))
                    else:
                        indices.append(
                            first + randomizer.randrange(2048 if j % 3 else 32)
                        )
            rvas = [keys[i] for i in indices]
            events.write(struct.pack(f"<I{len(rvas)}I", len(rvas), *rvas))
            counts = Counter(indices)
            end = min((step + 1) * 10, 245) * 1_000_000
            epochs.write(struct.pack("<QI", end, len(counts)))
            for pair in sorted(counts.items()):
                epochs.write(struct.pack("<II", *pair))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    fixture(parser.parse_args().directory)
