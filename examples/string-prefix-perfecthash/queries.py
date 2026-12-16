# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Write repeatable, checked hit and miss streams to a fresh directory."""

import argparse
import random
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", type=Path, help="printable ASCII, one key per line")
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=["exact", "longest"])
    parser.add_argument("--expand", type=int, help="numbered replicas of the keys")
    parser.add_argument(
        "--length", type=int, help="generate shared-head keys of this length"
    )
    parser.add_argument("--count", type=int, default=40000)
    parser.add_argument("--miss", type=int, choices=[0, 95], default=95)
    args = parser.parse_args()
    if args.count <= 0 or args.count % 20:
        parser.error("--count must be a positive multiple of 20")
    if args.out.exists() or args.out.is_symlink():
        parser.error("output directory must not exist")
    text = args.keys.read_bytes().decode("ascii").replace("\r\n", "\n")
    keys = text.split("\n")
    if keys[-1] == "":
        keys.pop()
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
    if (
        args.miss
        and args.mode == "longest"
        and all(chr(code) in ids for code in range(32, 127))
    ):
        parser.error("no single-byte mutation gives a miss")
    lengths = sorted({len(k) for k in keys}, reverse=True)
    missing = 2**32 - 1

    def oracle(q):
        if args.mode == "exact":
            return ids.get(q, missing)
        for length in lengths:
            if length <= len(q) and q[:length] in ids:
                return ids[q[:length]]
        return missing

    suffix = "" if args.mode == "exact" else "/payload"

    def find_miss():
        # Check the full printable alphabet, including space, if the
        # seeded non-space mutations fail on a densely populated set.
        for key in sorted(keys, key=len):
            # Mutating after an already matching prefix cannot make a miss.
            limit = len(key)
            if args.mode == "longest":
                for length in reversed(lengths):
                    if key[:length] in ids:
                        limit = length
                        break
            for pos in range(limit):
                for code in range(32, 127):
                    q = key[:pos] + chr(code) + key[pos + 1 :] + suffix
                    if oracle(q) == missing:
                        return q
        parser.error("no single-byte mutation gives a miss")

    rng = random.Random(1701)
    negative = [i < args.count * args.miss // 100 for i in range(args.count)]
    rng.shuffle(negative)
    fallback = None

    def query(miss):
        nonlocal fallback
        if miss and fallback is not None:
            return missing, fallback
        for _ in range(1000):
            key = rng.choice(keys)
            if miss:
                pos = rng.choice([0, len(key) - 1, rng.randrange(len(key))])
                key = key[:pos] + chr(rng.randrange(33, 127)) + key[pos + 1 :]
            q = key + suffix
            expected = oracle(q)
            if (expected == missing) == miss:
                return expected, q
        fallback = find_miss()
        return missing, fallback

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "stream"
        stage.mkdir()
        (stage / "keys.txt").write_text("\n".join(keys) + "\n", "ascii")
        with (stage / "queries.tsv").open("w", encoding="ascii") as out:
            for miss in negative:
                print(*query(miss), sep="\t", file=out)
        # An ordinary POSIX directory rename could replace an empty
        # directory created during generation. Reserve the name with an
        # exclusive mkdir. Move the complete TSV last so a driver can never
        # observe a truncated stream.
        try:
            args.out.mkdir(mode=0o700)
        except FileExistsError:
            parser.error("output directory already exists")
        (stage / "keys.txt").rename(args.out / "keys.txt")
        (stage / "queries.tsv").rename(args.out / "queries.tsv")


if __name__ == "__main__":
    main()
