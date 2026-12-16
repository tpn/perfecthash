# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Write repeatable, checked hit and miss streams to a fresh directory."""

import argparse
import ctypes
import errno
import os
import random
import sys
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


def publish(stage, output):
    """Move a closed stream into place without replacing any existing entry."""
    if os.name == "nt":
        # Windows rename already refuses an existing destination.
        stage.rename(output)
        return

    # Standard POSIX rename can replace an existing empty directory. Require
    # a filesystem and C library supporting atomic exclusive directory rename.
    libc = ctypes.CDLL(None, use_errno=True)
    source, target = os.fsencode(stage), os.fsencode(output)
    path = ctypes.c_char_p
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        current, no_replace = -100, 1  # AT_FDCWD, RENAME_NOREPLACE
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, path, ctypes.c_int, path, ctypes.c_uint]
        result = rename(current, source, current, target, no_replace)
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        exclusive = 4  # RENAME_EXCL
        rename = libc.renamex_np
        rename.argtypes = [path, path, ctypes.c_uint]
        result = rename(source, target, exclusive)
    else:
        raise OSError(errno.ENOSYS, "atomic exclusive rename unavailable")
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(output))


def shortest_prefixes(keys, shortest):
    # Each terminal covers a disjoint lexical interval. In sorted order,
    # only the last retained terminal could cover the next key.
    terminals = []
    for key in sorted(keys):
        if not terminals or not key.startswith(terminals[-1]):
            terminals.append(key)

    # Count uncovered paths in the implicit trie, stopping at the shortest
    # possible query. Every uncovered path would need at least one more key.
    counts = Counter(map(len, terminals))
    paths = 1
    for depth in range(1, shortest + 1):
        paths = paths * 95 - counts[depth]
        if not paths:
            return []
        if paths > len(terminals):
            break
    return terminals


def prefix_length(terminals, text):
    # The predecessor is the only possible matching terminal. This avoids
    # slicing a long query for every populated prefix length.
    i = bisect_right(terminals, text)
    if i and text.startswith(terminals[i - 1]):
        return len(terminals[i - 1])
    return 0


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
    suffix = "" if args.mode == "exact" else "/payload"
    lengths = sorted({len(k) for k in keys}, reverse=True)
    missing = 2**32 - 1
    terminals = []
    full = set()
    if args.miss and not suffix:
        counts = Counter(map(len, keys))
        capacity = 95
        length = 1
        while capacity <= len(keys):
            if counts[length] == capacity:
                full.add(length)
            capacity *= 95
            length += 1
        if len(full) == len(lengths):
            parser.error("no single-byte mutation gives a miss")
    if args.miss and suffix:
        terminals = shortest_prefixes(keys, lengths[-1] + len(suffix))
        if not terminals:
            parser.error("no single-byte mutation gives a miss")

    def oracle(q):
        if not suffix:
            return ids.get(q, missing)
        for length in lengths:
            if length <= len(q) and q[:length] in ids:
                return ids[q[:length]]
        return missing

    def is_miss(q):
        return not prefix_length(terminals, q) if suffix else q not in ids

    def find_miss():
        # Include space in the exhaustive search. Changing a byte after
        # a matching prefix cannot yield a miss.
        for key in sorted(keys, key=len):
            if len(key) in full:
                continue
            limit = prefix_length(terminals, key) if suffix else len(key)
            for pos in range(limit):
                for code in range(32, 127):
                    q = key[:pos] + chr(code) + key[pos + 1 :] + suffix
                    if is_miss(q) and oracle(q) == missing:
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
            if not miss or is_miss(q):
                return oracle(q), q
        fallback = find_miss()
        return missing, fallback

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "stream"
        stage.mkdir(mode=0o700)
        (stage / "keys.txt").write_text("\n".join(keys) + "\n", "ascii")
        with (stage / "queries.tsv").open("w", encoding="ascii") as out:
            for miss in negative:
                print(*query(miss), sep="\t", file=out)
        try:
            publish(stage, args.out)
        except FileExistsError:
            parser.error("output directory already exists")
        except OSError as error:
            parser.error(f"cannot publish query stream: {error}")


if __name__ == "__main__":
    main()
