# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Time resident and host-visible paths on batches of independent records."""
import argparse
import csv
import os
import sys
from decimal import Decimal
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import regex
from native import splitter
from plan import merges, read_utf8, split, train
from timing import timed


def hf_model(enc, rules):
    from tokenizers import Regex, Tokenizer, models
    from tokenizers import pre_tokenizers as pre

    # ByteLevel's reversible byte alphabet.
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    alphabet = {i: chr(i) for i in direct}
    for i in range(256):
        if i not in alphabet:
            alphabet[i] = chr(256 + len(alphabet) - len(direct))
    names = {rank: "".join(alphabet[b] for b in s)
             for s, rank in enc._mergeable_ranks.items()}
    vocab = {name: rank for rank, name in names.items()}
    tok = Tokenizer(models.BPE(vocab, [(names[a], names[b]) for a, b, _ in rules]))
    # Oniguruma uses a line anchor for $ and a different possessive syntax.
    pattern = enc._pat_str.replace("$", r"\z").replace("1,3}+", "1,3}")
    tok.pre_tokenizer = pre.Sequence([
        pre.Split(Regex(pattern), behavior="isolated"),
        pre.ByteLevel(add_prefix_space=False, use_regex=False)])
    return tok


def batch(source, size):
    if not 1 <= size <= 64 << 20 or not source:
        raise ValueError("expected nonempty input and 1..67108864 bytes")
    raw = (source * (size // len(source) + 1))[:size]
    # All engines see the same UTF-8 records, including space padding where
    # a byte limit would otherwise cut through a multi-byte character.
    records = []
    for i in range(0, size, 1 << 16):
        block = raw[i:i + (1 << 16)]
        text = block.decode("utf-8", errors="ignore")
        records.append(text + " " * (len(block) - len(text.encode())))
    return records


def prepare(segment, records):
    blocks, offsets = [], [np.zeros(1, dtype=np.uint32)]
    base = 0
    for record in records:
        data, ends = segment(record)
        blocks.append(data)
        offsets.append(ends[1:] + base)
        base += len(data)
    return b"".join(blocks), np.concatenate(offsets)


def break_even(setup, latency, reference):
    """First positive K after which setup + K*p stays no slower."""
    delta = Decimal(str(latency)) - Decimal(str(reference))
    if delta >= 0:
        return 1 if not delta and not setup else ""
    return max(1, int((Decimal(str(setup)) / -delta).to_integral_value(
        rounding="ROUND_CEILING")))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--encoding", choices=["cl100k_base", "o200k_base"],
                        default="cl100k_base")
    parser.add_argument("--sizes", type=int, nargs="+",
                        default=[1024, 16384, 262144, 1048576, 4194304, 67108864])
    parser.add_argument("--capacity", type=int, nargs="+", default=[0])
    parser.add_argument("--gpu", choices=("global", "shared", "cuco", "ordered"),
                        nargs="+", action="extend", default=[])
    parser.add_argument("--hf", action="store_true")
    parser.add_argument("--splitter", choices=("native", "regex", "both"),
                        default="native")
    parser.add_argument("--trials", type=int, default=3,
                        help="round up to an even count with --splitter both")
    args = parser.parse_args(argv)
    if len(args.gpu) != len(set(args.gpu)):
        parser.error("each GPU mode can be requested only once")
    if args.trials < 1 or (any(args.capacity) and not args.train):
        parser.error(
            "positive trials and training data for nonzero capacities required")
    if args.splitter == "both":
        args.trials += args.trials % 2
    return args


def main():
    # All lookup comparisons use the same host pilot builder.
    os.environ["PERFECT_HASH_PILOT_CUDA"] = "0"
    from ph_bpe import Model

    args = parse_args()
    import tiktoken

    source = args.input.read_bytes()
    source.decode()
    training = read_utf8(args.train) if args.train else ""
    enc = tiktoken.get_encoding(args.encoding)
    rule_ms, rules = timed(lambda: merges(enc._mergeable_ranks))
    # Hold the lookup model fixed across paired splitter measurements.
    paths = {}
    if args.splitter in ("native", "both"):
        paths["native"] = timed(lambda: splitter(enc))
    pattern_ms, pattern = 0, None
    if args.splitter != "native" or any(args.capacity):
        pattern_ms, pattern = timed(lambda: regex.compile(enc._pat_str))
    if args.splitter in ("regex", "both"):
        paths["regex"] = (pattern_ms, partial(split, pattern))
    if args.hf:
        hf_ms, hf = timed(lambda: hf_model(enc, rules))
    caches = []
    for capacity in args.capacity:
        build_cache = partial(train, enc, training, capacity, pattern=pattern)
        caches.append((capacity, *timed(build_cache)))
    writer = None

    def benchmark_size(size):
        records = batch(source, size)

        def one():
            return [enc.encode_ordinary(record) for record in records]

        expected = np.concatenate([np.asarray(x, dtype=np.uint32) for x in one()])
        reference = median(timed(one)[0] for _ in range(args.trials))

        def emit(mode, setup, wall, resident="", info=None, stats=None, capacity=0,
                 entries=0, storage="", path="", split_ms="", split_setup=""):
            info = info or {}
            nonlocal writer
            row = {
                "encoding": enc.name, "size": size, "records": len(records),
                "trials": args.trials,
                "tokens": len(expected), "mode": mode, "capacity": capacity,
                "entries": entries, "setup_ms": setup, "pass_ms": wall,
                "splitter": path, "split_ms": split_ms, "split_setup_ms": split_setup,
                "split_table_bytes": 0x110000 if path == "native" else 0,
                "resident_ms": resident, "upload_ms": info.get("upload_ms", ""),
                "download_ms": info.get("download_ms", ""),
                "fallback_bytes": info.get("fallback_bytes", ""),
                "table_bytes": info.get("storage", storage),
                "scratch_bytes": info.get("scratch", ""),
                "shared_bytes": info.get("shared", ""),
                "MB_s": size / (wall * 1000),
                "Mtokens_s": len(expected) / (wall * 1000),
                "K": break_even(setup, wall, reference),
            }
            for key in ("byte", "small", "medium", "large", "cache", "tail"):
                row[key] = (stats or {}).get(key, "")
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()

        emit("tiktoken-1", 0, reference)
        baselines = [("tiktoken-8", 0,
                      lambda: enc.encode_ordinary_batch(records, num_threads=8))]
        if args.hf:
            baselines.append(("hf-bpe", rule_ms + hf_ms,
                              lambda: [hf.encode(x).ids for x in records]))
        for name, setup, run in baselines:
            np.testing.assert_array_equal(np.concatenate(run()), expected)
            emit(name, setup, median(timed(run)[0] for _ in range(args.trials)))

        for capacity, cache_ms, cache in caches:
            for mode in ["scalar", "rawdog", *args.gpu]:
                gpu = mode not in ("scalar", "rawdog")
                # Give each mode a fresh model. Replacing an uploaded
                # device inside prepare would time the previous teardown.
                build_ms, model = timed(partial(
                    Model, enc._mergeable_ranks, rules, cache, mode != "scalar"))
                extra = timed(partial(model.prepare, mode))[0] if gpu else 0
                setup = rule_ms + cache_ms + build_ms + extra
                samples = {name: [] for name in paths}
                # Warm every path once, then alternate order within a pair.
                # Include creation of the UTF-8 batch and its byte offsets.
                order = list(paths)
                for trial in range(args.trials + 1):
                    for name in order:
                        segment = paths[name][1]
                        start = perf_counter_ns()
                        data, ends = prepare(segment, records)
                        middle = perf_counter_ns()
                        actual, info = model.encode(data, ends, int(gpu))
                        stop = perf_counter_ns()
                        np.testing.assert_array_equal(actual, expected)
                        del actual, data, ends
                        if trial:
                            samples[name].append(((stop - start) / 1e6,
                                                  (middle - start) / 1e6,
                                                  (stop - middle) / 1e6, info))
                    order.reverse()
                for name, rows in samples.items():
                    wall, splitting, encoding, results = zip(*rows, strict=True)
                    stats = None if gpu else results[0]
                    info = {}
                    if gpu:
                        info = {k: median(r[k] for r in results) for k in results[0]}
                    cost = paths[name][0]
                    # Cache training uses the compiled regex even on
                    # the native path. Charge its cost exactly once.
                    training_regex = pattern_ms if capacity and name == "native" else 0
                    emit(mode, setup + cost + training_regex, median(wall),
                         info["resident_ms"] if gpu else median(encoding),
                         info, stats, capacity, len(cache), model.storage,
                         name, median(splitting), cost)
                del model

    for size in args.sizes:
        benchmark_size(size)


if __name__ == "__main__":
    main()
