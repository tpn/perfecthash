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


def shortest_prefixes(keys, lengths, suffix):
    # Each terminal covers a disjoint lexical interval. In sorted order,
    # only the last retained terminal could cover the next key.
    terminals = []
    for key in sorted(keys):
        if not terminals or not key.startswith(terminals[-1]):
            terminals.append(key)

    # Every open path needs at least one terminal below it to be covered.
    # If all paths close, a finite miss must end strictly inside a terminal
    # and have the generated suffix immediately after a populated length.
    counts = Counter(map(len, terminals))
    paths = 1
    for depth in range(1, max(counts) + 1):
        paths = paths * 95 - counts[depth]
        if not paths:
            sizes = set(lengths)
            for key in terminals:
                start = key.find(suffix, 0, len(key) - 1)
                while start != -1:
                    if start in sizes:
                        return terminals
                    start = key.find(suffix, start + 1, len(key) - 1)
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


def exact_miss(ids, width):
    # Binary search the sorted keys for the first missing base-95 rank.
    # After that gap, every key's rank exceeds its dense array index.
    group = sorted(k for k in ids if len(k) == width)

    def digits(rank):
        result = bytearray(b" " * width)
        pos = width
        while rank:
            pos -= 1
            rank, digit = divmod(rank, 95)
            result[pos] += digit
        return result.decode("ascii")

    lo, hi = 0, len(group)
    while lo < hi:
        mid = (lo + hi) // 2
        if group[mid] == digits(mid):
            lo = mid + 1
        else:
            hi = mid
    # Each intermediate string before the first miss is itself a member.
    # Thus the last step changes exactly one byte of a stored key.
    key = group[0]
    for pos, c in enumerate(digits(lo)):
        if key[pos] != c:
            key = key[:pos] + c + key[pos + 1 :]
            if key not in ids:
                return key
    raise RuntimeError("expected an unsaturated key length")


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
    try:
        with args.keys.open(encoding="ascii", newline="\n") as source:
            keys = [
                line[:-2] if line.endswith("\r\n") else line.rstrip("\n")
                for line in source
            ]
    except UnicodeDecodeError:
        parser.error("expected printable ASCII keys")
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
        terminals = shortest_prefixes(keys, lengths, suffix)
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
        if not suffix:
            return exact_miss(ids, min(set(lengths) - full))

        # Only bytes up through the longest terminal matter. Keys sharing
        # that prefix have the same possible mutations before their match.
        width = max(map(len, terminals))
        if all(len(t) == width for t in terminals):
            # Every stored key starts with a terminal of this width. A
            # gap here also excludes longer keys, independent of suffix.
            return exact_miss(ids, width) + suffix
        seen = set()
        for key in sorted(keys, key=len):
            head = key[:width]
            if head in seen:
                continue
            seen.add(head)
            limit = prefix_length(terminals, head)
            for pos in range(limit):
                for code in range(32, 127):
                    q = head[:pos] + chr(code) + head[pos + 1 :] + suffix
                    if is_miss(q):
                        return key[:pos] + chr(code) + key[pos + 1 :] + suffix
        parser.error("no single-byte mutation gives a miss")

    rng = random.Random(1701)
    negative = [i < args.count * args.miss // 100 for i in range(args.count)]
    rng.shuffle(negative)
    fallback = None
    sampled = False

    def query(miss):
        nonlocal fallback, sampled
        if miss and fallback is not None:
            return missing, fallback
        for _ in range(1000):
            key = rng.choice(keys)
            if miss:
                pos = rng.choice([0, len(key) - 1, rng.randrange(len(key))])
                key = key[:pos] + chr(rng.randrange(33, 127)) + key[pos + 1 :]
            q = key + suffix
            if not miss:
                return oracle(q), q
            if is_miss(q):
                if not sampled:
                    if oracle(q) != missing:
                        raise RuntimeError("mutation oracle mismatch")
                    sampled = True
                return missing, q
        fallback = find_miss()
        if oracle(fallback) != missing:
            raise RuntimeError("mutation oracle mismatch")
        return missing, fallback

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "stream"
        stage.mkdir(mode=0o700)
        with (stage / "keys.txt").open("w", encoding="ascii") as out:
            for key in keys:
                print(key, file=out)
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
