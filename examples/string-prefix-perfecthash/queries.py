# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Write repeatable, checked hit and miss streams to a fresh directory."""

import argparse
import ctypes
import os
import random
import sys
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
        raise OSError("atomic exclusive rename unavailable")
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(output))


def prefix_miss(keys, suffix):
    # Only needed when random sampling fails. Store the shortest terminals
    # (None). A longer key below a terminal cannot affect membership.
    root = {}
    for key in sorted(keys, key=len):
        node = root
        for c in key[:-1]:
            node = node.setdefault(c, {})
            if node is None:
                break
        if node is not None:
            node[key[-1]] = None

    for key in keys:
        query = key + suffix
        node = root
        for pos in range(len(key)):
            # Follow each alternative until the first missing edge or
            # terminal. Materialize a new string only for a verified miss.
            for code in range(32, 127):
                c = chr(code)
                if c == key[pos]:
                    continue
                branch = node.get(c, {})
                i = pos + 1
                while branch and i < len(query):
                    branch = branch.get(query[i], {})
                    i += 1
                if branch is not None:
                    return key[:pos] + c + query[pos + 1 :]
            node = node[key[pos]]
            if node is None:
                break
    return None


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

    def oracle(q, reject=False):
        if args.mode == "exact":
            return ids.get(q, missing)
        # A rejected mutation needs only one hit, in any order.
        for length in reversed(lengths) if reject else lengths:
            if length <= len(q) and q[:length] in ids:
                return ids[q[:length]]
        return missing

    def find_miss():
        # Check the full printable alphabet, including space, if the
        # seeded non-space mutations fail on a densely populated set.
        if suffix:
            mutation = prefix_miss(keys, suffix)
            if mutation is not None and oracle(mutation) == missing:
                return mutation
        else:
            for key in keys:
                for pos in range(len(key)):
                    for code in range(32, 127):
                        q = key[:pos] + chr(code) + key[pos + 1 :]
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
            expected = oracle(q, reject=miss)
            if (expected == missing) == miss:
                return expected, q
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
