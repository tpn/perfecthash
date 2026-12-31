# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Write repeatable, checked hit and miss streams to a fresh directory."""

import argparse
import ctypes
import errno
import os
import random
import stat
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from operator import ne
from pathlib import Path
from tempfile import TemporaryDirectory


def check_parent(parent, info):
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(str(parent))
    shared = info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
    sticky = info.st_mode & stat.S_ISVTX
    if info.st_uid not in (0, os.geteuid()) or (shared and not sticky):
        raise PermissionError("use a trusted, private output parent")


def prepare_parent(output):
    """Start at a trusted existing parent and create private subdirectories."""
    if os.name != "posix":
        output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        return

    # The caller controls the path to the nearest existing directory.
    # Reject shared parents where another user can replace our entries.
    missing = []
    for parent in output.parents:
        try:
            info = parent.stat()
        except FileNotFoundError:
            missing.append(parent)
            continue
        check_parent(parent, info)
        break
    else:
        raise FileNotFoundError("no existing parent for output")

    # Recursive mkdir only applies its mode to the last directory.
    probe = False
    for parent in reversed(missing):
        # After a newly created component, ".." can reveal an existing
        # subtree. Check it as such until the first missing directory.
        if parent.name == ".." or probe:
            try:
                info = parent.stat()
            except FileNotFoundError:
                probe = False
            else:
                check_parent(parent, info)
                probe = True
                continue
        try:
            parent.mkdir(mode=0o700)
        except FileExistsError:
            # A concurrent run can create a common private directory.
            info = parent.lstat()
            if (
                not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
            ):
                raise


def private_file(path, flags):
    return os.open(path, flags, 0o600)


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


def shortest_prefixes(keys):
    # Each terminal covers a disjoint lexical interval. In sorted order,
    # only the last retained terminal could cover the next key.
    terminals = []
    for key in sorted(keys):
        if not terminals or not key.startswith(terminals[-1]):
            terminals.append(key)

    return terminals


def has_neighbor(head, group, ids):
    # Scan small groups. For larger groups there are only 94 other
    # printable bytes per position to look up in the original dictionary.
    if len(group) <= 94 * len(head):
        for key in group:
            diff = map(ne, key, head)
            if any(diff) and not any(diff):
                return True
    else:
        for i, original in enumerate(head):
            before, after = head[:i], head[i + 1 :]
            for code in range(32, 127):
                if chr(code) != original and before + chr(code) + after in ids:
                    return True
    return False


def short_misses(width, ids, suffix, terminals):
    # One and two bytes only. A missing pair is a one-edit neighbor
    # exactly when either its first or its last byte occurs in place.
    alphabet = "".join(map(chr, range(32, 127)))
    if width == 1:
        heads = alphabet
    else:
        first = set()
        last = set()
        for key in ids:
            if len(key) == 2:
                first.add(key[0])
                last.add(key[1])
        heads = (
            a + b for a in alphabet for b in alphabet if a in first or b in last
        )
    return [
        head + suffix for head in heads
        if head not in ids and not prefix_length(terminals, head + suffix)
    ]


def apply_edit(edit, suffix):
    key, pos, replacement = edit
    return key[:pos] + replacement + key[pos + 1 :] + suffix


EDIT_CHUNK = 4096


def edit_hits(edit, suffix, terminals):
    # Terminals have disjoint lexical ranges. Compare the proposed
    # query directly, so no rejected edit needs a copy of a long key.
    key, pos, other = edit
    width = len(key)
    if width < EDIT_CHUNK:
        return bool(prefix_length(terminals, apply_edit(edit, suffix)))
    lo, hi = 0, len(terminals)
    while lo < hi:
        mid = (lo + hi) // 2
        terminal = terminals[mid]
        common = min(len(terminal), width)
        for start in range(0, common, EDIT_CHUNK):
            stop = min(start + EDIT_CHUNK, common)
            if start <= pos < stop:
                left = key[start:pos] + other + key[pos + 1 : stop]
            else:
                left = key[start:stop]
            right = terminal[start:stop]
            if left != right:
                break
        else:
            if len(terminal) <= width:
                return True
            # The whole edited key matches. Only the suffix can remain.
            left = suffix
            right = terminal[width : width + len(suffix) + 1]
            if left.startswith(right):
                return True
        if left < right:
            hi = mid
        else:
            lo = mid + 1
    return False


def guarded_edit(edit, suffix, terminals):
    if not terminals:
        return apply_edit(edit, suffix)
    if len(edit[0]) < EDIT_CHUNK:
        q = apply_edit(edit, suffix)
        return None if prefix_length(terminals, q) else q
    return None if edit_hits(edit, suffix, terminals) else apply_edit(edit, suffix)


def prefix_probe(keys, suffix, terminals):
    # A known miss proves feasibility without walking a long shared
    # prefix. Sample at most 16 terminals without advancing the stream RNG.
    stride = (len(keys) + 15) // 16
    for key in keys[::stride]:
        for pos in (0, len(key) - 1):
            other = " " if key[pos] != " " else "~"
            # Retain only a reference to the original key and the edit.
            edit = (key, pos, other)
            if not edit_hits(edit, suffix, terminals):
                return edit
    return None


def prefix_miss(terminals, ids, suffix, best=None):
    # Traverse the trie one level at a time. A node is a contiguous
    # interval of terminals sharing the same first depth bytes. A missing
    # edge lets us mutate one child to a miss, whatever follows it.
    by_length = defaultdict(list)
    for key in ids:
        by_length[len(key)].append(key)
    widths = sorted(by_length)
    shortest = widths[0]
    # A mutation can take an occupied edge and diverge much later.
    # Try the shortest keys independently of their lexical position.
    short = prefix_probe(by_length[shortest], suffix, terminals)
    if short is not None:
        return apply_edit(short, suffix)
    level = [(0, len(terminals))]
    depth = 0
    if best and len(best[0]) == shortest:
        return apply_edit(best, suffix)
    while level and (best is None or depth < len(best[0])):
        children = []
        for start, stop in level:
            # A finite miss may stop inside a terminal or leave the
            # trie during the suffix. Check each internal head once.
            if depth in by_length:
                head = terminals[start][:depth]
                if not prefix_length(terminals, head + suffix) and has_neighbor(
                    head, by_length[depth], ids
                ):
                    return head + suffix
            first = start
            child_base = len(children)
            gap = None
            expected = 32
            while start < stop:
                key = terminals[start]
                # Remember the gap but visit every occupied sibling.
                # A later subtree may contain a much shorter miss.
                code = ord(key[depth])
                if expected < code and gap is None:
                    gap = expected
                expected = code + 1
                end = start + 1
                while end < stop and terminals[end][depth] == key[depth]:
                    end += 1
                if len(key) > depth + 1:
                    children.append((start, end))
                start = end
            if gap is None and expected < 127:
                gap = expected
            if gap is not None:
                # Any descendant can take this edge. Prefer a short
                # representative before reusing it across a stream.
                key = min(terminals[first:stop], key=len)
                if best is None or len(key) < len(best[0]):
                    best = (key, depth, chr(gap))
                    if len(key) == shortest:
                        return apply_edit(best, suffix)
                # No deeper open edge in this range can improve on the
                # shortest representative. Retain children only if a
                # shorter finite query can end in this subtree.
                i = bisect_right(widths, depth)
                if i == len(widths) or widths[i] >= len(best[0]):
                    del children[child_base:]
        level = children
        depth += 1

    return apply_edit(best, suffix) if best else None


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


def schedule(count, miss, rng):
    # Shuffle one benchmark-sized block at a time. Every block length
    # is a multiple of 20, including the last one.
    while count:
        size = min(40000, count)
        n = size * miss // 100
        flags = [True] * n + [False] * (size - n)
        rng.shuffle(flags)
        yield from flags
        count -= size


def read_keys(source, count, budget, collect=True):
    """Read only contributing keys, optionally checking sizes without retention."""
    keys = []
    parts = []
    rows = width = 0
    while count is None or rows < count:
        block = source.readline(1024 * 1024)
        if not block:
            if width:
                rows += 1
                if collect:
                    keys.append("".join(parts))
            break
        if block.endswith(b"\r"):
            # CRLF may straddle the read bound. A bare CR is invalid.
            if source.read(1) != b"\n":
                raise ValueError("expected printable ASCII keys")
            block += b"\n"
        end = block.endswith(b"\n")
        if end:
            block = block[:-2] if block.endswith(b"\r\n") else block[:-1]
        width += len(block)
        if budget is not None:
            budget -= len(block)
            if budget < 0:
                raise ValueError("key bytes exceed the 32-bit arena")
        if not block.isascii():
            raise ValueError("expected printable ASCII keys")
        key = block.decode("ascii")
        if not key.isprintable() or (end and not width):
            raise ValueError("expected nonempty printable keys")
        if collect:
            parts.append(key)
        if end:
            if collect:
                keys.append("".join(parts))
                parts.clear()
            rows += 1
            width = 0
    if not rows:
        raise ValueError("expected nonempty printable keys")
    return keys


def mutate(rng, key, suffix, low, limit=None, terminals=None, singles=()):
    if limit is not None and len(key) + len(suffix) > limit:
        return None
    pos = rng.choice([0, len(key) - 1, rng.randrange(len(key))])
    replacement = chr(rng.randrange(low, 127))
    if replacement == key[pos]:
        return None
    # Reject guaranteed hits before copying the query.
    if not pos and replacement in singles:
        return None
    return guarded_edit((key, pos, replacement), suffix, terminals)


def trim_pool(pool):
    limit = 2 * min(map(len, pool))
    return [q for q in pool if len(q) <= limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", type=Path, help="printable ASCII, one key per line")
    parser.add_argument("out", type=Path, help="new directory under a trusted path")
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

    def check_size(size):
        if size > 2**32 - 1:
            parser.error("key bytes exceed the 32-bit arena")

    if args.expand is not None and not 1 <= args.expand <= 1000000:
        parser.error("--expand must be in [1, 1000000]")
    if args.length is not None:
        if args.expand is None:
            parser.error("--length requires --expand")
        if args.length < 6:
            parser.error("--length must be at least 6")
        check_size(args.expand * args.length)

    try:
        with args.keys.open("rb") as raw:
            if args.length is not None:
                # Only validate the placeholder. No input bytes are stored.
                read_keys(raw, 1, None, collect=False)
            else:
                budget = 2**32 - 1 - 7 * (args.expand or 0)
                if os.fstat(raw.fileno()).st_size > budget:
                    read_keys(raw, args.expand, budget, collect=False)
                    raw.seek(0)
                keys = read_keys(raw, args.expand, budget)
    except ValueError as error:
        parser.error(str(error))

    if args.length is not None:
        keys = ["x" * (args.length - 6) + f"{i:06d}" for i in range(args.expand)]
    elif args.expand:
        rounds, tail = divmod(args.expand, len(keys))
        check_size(
            7 * args.expand
            + rounds * sum(map(len, keys))
            + sum(map(len, keys[:tail]))
        )
        keys = [f"{keys[i % len(keys)]}/{i:06d}" for i in range(args.expand)]
    ids = {k: i for i, k in enumerate(keys)}
    if len(ids) != len(keys):
        parser.error("duplicate keys")
    suffix = "" if args.mode == "exact" else "/payload"
    lengths = sorted({len(k) for k in keys})
    missing = 2**32 - 1
    terminals = []
    verified = None
    full = set()
    short = {}
    blocked = Counter()
    if args.miss and suffix:
        terminals = shortest_prefixes(keys)
        probe = prefix_probe(terminals, suffix, terminals)
        if probe is None:
            verified = prefix_miss(terminals, ids, suffix)
            if verified is None:
                parser.error("no single-byte mutation gives a miss")
    if args.miss:
        counts = Counter(map(len, keys))
        for width in (1, 2):
            if width in counts:
                short[width] = short_misses(width, ids, suffix, terminals)
                if not short[width]:
                    full.add(width)
        # Single-byte prefixes block replacements across all lengths.
        if suffix and counts[1] * 2 >= 95:
            blocked.update(dict.fromkeys(lengths, 32))
        length, capacity = 1, 95
        while capacity <= 2 * len(keys):
            if counts[length] == capacity:
                full.add(length)
            elif counts[length] * 2 >= capacity:
                blocked[length] = 32
            capacity *= 95
            length += 1
        if len(full) == len(lengths):
            parser.error("no single-byte mutation gives a miss")
    candidates = [k for k in keys if len(k) not in full] if full else keys

    # A one-character replacement can be checked directly against ids.
    singles = ids if suffix and 1 in lengths else ()

    def oracle(q):
        if not suffix:
            return ids.get(q, missing)
        for i in range(bisect_right(lengths, len(q)) - 1, -1, -1):
            prefix = q[:lengths[i]]
            if prefix in ids:
                return ids[prefix]
        return missing

    rng = random.Random(1701)
    fallback = []
    sampled = False

    gaps = {}

    def retry(key):
        # Try a space at this length before drawing another key.
        width = len(key)
        if width in short:
            return rng.choice(short[width])
        if terminals and key[0] in singles:
            if " " in singles or key[0] == " ":
                return None
            return guarded_edit((key, 0, " "), suffix, terminals)
        pos = rng.randrange(width)
        if key[pos] != " ":
            q = guarded_edit((key, pos, " "), suffix, terminals)
            if q is not None and (suffix or q not in ids):
                return q
        if suffix:
            edit = prefix_probe([key], suffix, terminals)
            return apply_edit(edit, suffix) if edit else None
        if width not in gaps:
            gaps[width] = exact_miss(ids, width)
        return gaps[width]

    def query(miss):
        nonlocal sampled, verified
        if not miss:
            q = rng.choice(keys) + suffix
            return oracle(q), q
        if fallback:
            return missing, rng.choice(fallback)
        for _ in range(1000):
            key = rng.choice(candidates)
            width = len(key)
            q = mutate(rng, key, suffix, 33, None, terminals, singles)
            if q is None or (not suffix and q in ids):
                blocked[width] += 1
                if blocked[width] < 32:
                    continue
                q = retry(key)
                if q is None:
                    continue
            elif blocked[width] < 32:
                blocked[width] = 0
            if not sampled:
                if oracle(q) != missing:
                    raise RuntimeError("mutation oracle mismatch")
                sampled = True
            return missing, q

        # Extremely dense inputs may have very few valid negatives.
        # Seed the pool with guaranteed misses, then sample with space.
        if suffix:
            # A probe proves feasibility. It can be an outlier, so do
            # the full search before allowing repeated draws.
            fallback.append(
                verified
                if probe is None
                else prefix_miss(terminals, ids, suffix, probe)
            )
            verified = None
        else:
            for width in sorted(set(lengths) - full)[:8]:
                if fallback and width > 2 * len(fallback[0]):
                    break
                fallback.append(exact_miss(ids, width))
        # Do not amplify long outliers by repeatedly drawing them with
        # the same probability as a short miss. Keep pool widths within
        # a factor of two of the shortest member, including sampled ones.
        limit = 2 * len(fallback[0])
        # Sample by length here. A large population whose every edit
        # is covered should not crowd out a small set of viable keys.
        groups = defaultdict(list)
        for key in candidates:
            if len(key) + len(suffix) <= limit:
                groups[len(key)].append(key)
        widths = sorted(groups)
        for attempt in range(1000):
            width = widths[attempt % len(widths)]
            if width in short:
                q = rng.choice(short[width])
            else:
                key = rng.choice(groups[width])
                q = mutate(rng, key, suffix, 32, limit, terminals, singles)
            if q is not None and (suffix or q not in ids) and q not in fallback:
                fallback.append(q)
                limit = min(limit, 2 * len(q))
                fallback[:] = trim_pool(fallback)
                del widths[bisect_right(widths, limit - len(suffix)) :]
                if len(fallback) == 32:
                    break
        if any(oracle(q) != missing for q in fallback):
            raise RuntimeError("mutation oracle mismatch")
        print(f"Reusing {len(fallback)} fallback negatives", file=sys.stderr)
        return missing, rng.choice(fallback)

    try:
        prepare_parent(args.out)
    except OSError as error:
        parser.error(f"cannot prepare output directory: {error}")
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "stream"
        stage.mkdir(mode=0o700)
        with open(
            stage / "keys.txt", "x", encoding="ascii", opener=private_file
        ) as out:
            for key in keys:
                print(key, file=out)
        with open(
            stage / "queries.tsv", "x", encoding="ascii", opener=private_file
        ) as out:
            for miss in schedule(args.count, args.miss, rng):
                print(*query(miss), sep="\t", file=out)
        try:
            publish(stage, args.out)
        except FileExistsError:
            parser.error("output directory already exists")
        except OSError as error:
            parser.error(f"cannot publish query stream: {error}")


if __name__ == "__main__":
    main()
