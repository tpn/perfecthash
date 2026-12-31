# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Construct canonical BPE rules and a frequency-ranked cache of whole pieces."""
from collections import Counter
from functools import partial
from itertools import accumulate, pairwise

import numpy as np
import regex


def merges(vocab):
    """Return (left, right, output) in increasing merge priority."""
    rules = []
    for token in sorted(vocab, key=vocab.get):
        if len(token) == 1:
            continue
        parts = [token[i:i + 1] for i in range(len(token))]
        while len(parts) > 2:
            rank, i = min((vocab.get(a + b, 1 << 32), i)
                          for i, (a, b) in enumerate(pairwise(parts)))
            if rank >= vocab[token]:
                raise ValueError("unreachable vocabulary entry")
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        left, right = map(vocab.__getitem__, parts)
        if max(left, right) >= vocab[token]:
            raise ValueError("non-monotone vocabulary")
        rules.append((left, right, vocab[token]))
    return rules


def pieces(pattern, text):
    end = 0
    for match in pattern.finditer(text):
        if match.start() != end or match.end() <= end:
            raise ValueError("incomplete split")
        end = match.end()
        yield match.group().encode()
    if end != len(text):
        raise ValueError("trailing unmatched text")


def split(pattern, text):
    data = text.encode()
    if len(data) > 2**31 - 1:
        raise ValueError("batch exceeds 2 GiB")
    lengths = map(len, pieces(pattern, text))
    return data, np.fromiter(accumulate(lengths, initial=0), dtype=np.uint32)


def read_utf8(path):
    """Preserve the original CR and LF bytes in training and test inputs."""
    return path.read_bytes().decode("utf-8")


def train(enc, text, capacity, *, pattern=None):
    if capacity < 0:
        raise ValueError("negative cache capacity")
    if not capacity:
        return {}
    if pattern is None:
        pattern = regex.compile(enc._pat_str)
    counts = Counter(x for x in pieces(pattern, text)
                     if x not in enc._mergeable_ranks)
    cache = {}
    for piece, _ in counts.most_common():
        ids = enc._encode_single_piece(piece)
        if 2 <= len(ids) <= 3:
            cache[piece] = ids
            if len(cache) == capacity:
                break
    return cache


def encode_allowed(model, enc, text, gpu=False, *, prepare=None):
    """Allow all built-in specials. Split ordinary spans around exact literals."""
    if prepare is None:
        prepare = partial(split, regex.compile(enc._pat_str))
    ids = []

    def ordinary(span):
        if span:
            data, ends = prepare(span)
            ids.extend(model.encode(data, ends, int(gpu))[0].tolist())

    start = 0
    pos = text.find("<")
    while pos >= 0:
        for marker, rank in enc._special_tokens.items():
            if text.startswith(marker, pos):
                ordinary(text[start:pos])
                ids.append(rank)
                start = pos + len(marker)
                break
        pos = text.find("<", max(start, pos + 1))
    ordinary(text[start:])
    return ids
