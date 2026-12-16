# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Write repeatable, checked hit and miss streams to a fresh directory."""

import argparse
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", type=Path, help="printable ASCII, one key per line")
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=["exact", "longest"])
    parser.add_argument("--expand", type=int, help="numbered replicas of the keys")
    parser.add_argument("--length", type=int, help="generate shared-head keys of this length")
    parser.add_argument("--count", type=int, default=40000)
    parser.add_argument("--miss", type=int, choices=[0, 95], default=95)
    args = parser.parse_args()
    if args.count <= 0 or args.count % 20:
        parser.error("--count must be a positive multiple of 20")
    keys = args.keys.read_text("ascii").splitlines()
    if not keys or any(not k or not k.isprintable() for k in keys):
        parser.error("expected nonempty printable keys")
    if args.expand is not None:
        if not 1 <= args.expand <= 1000000:
            parser.error("--expand must be in [1, 1000000]")
        if args.length is None:
            keys = [f"{keys[i % len(keys)]}/{i:06d}" for i in range(args.expand)]
        else:
            if args.length < 6:
                parser.error("--length must be at least 6")
            keys = ["x" * (args.length - 6) + f"{i:06d}" for i in range(args.expand)]
    elif args.length is not None:
        parser.error("--length requires --expand")
    ids = {k: i for i, k in enumerate(keys)}
    if len(ids) != len(keys):
        parser.error("duplicate keys")
    lengths = sorted({len(k) for k in keys}, reverse=True)
    missing = 2**32 - 1

    def oracle(q):
        if args.mode == "exact":
            return ids.get(q, missing)
        for length in lengths:
            if length <= len(q) and q[:length] in ids:
                return ids[q[:length]]
        return missing

    rng = random.Random(1701)
    negative = [i < args.count * args.miss // 100 for i in range(args.count)]
    rng.shuffle(negative)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "keys.txt").write_text("\n".join(keys) + "\n", "ascii")
    with (args.out / "queries.tsv").open("w", encoding="ascii") as out:
        for miss in negative:
            for _ in range(1000):
                key = rng.choice(keys)
                if miss:
                    pos = rng.choice([0, len(key) - 1, rng.randrange(len(key))])
                    key = key[:pos] + chr(rng.randrange(33, 127)) + key[pos + 1 :]
                q = key if args.mode == "exact" else key + "/payload"
                expected = oracle(q)
                if (expected == missing) == miss:
                    break
            else:
                raise ValueError("cannot generate requested miss mix")
            print(expected, q, sep="\t", file=out)


if __name__ == "__main__":
    main()
