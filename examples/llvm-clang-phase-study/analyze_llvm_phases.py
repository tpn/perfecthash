#!/usr/bin/env python3
# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0

"""Cluster sparse function-entry histograms and select full-domain graph probes."""

import argparse
import csv
import heapq
import json
import math
import re
import struct
from collections import Counter
from contextlib import suppress
from itertools import combinations
from pathlib import Path

# Heuristics for interpreting a cluster, independent of the model inputs.
GROUPS = {
    "Frontend": {
        "Driver": r"clang::driver::",
        "Lex": r"clang::(Lexer|Preprocessor|TokenLexer|HeaderSearch)",
        "Parse": r"clang::Parser",
        "Sema": r"clang::(Sema|Template|TreeTransform|Overload|ASTContext)",
    },
    "IRGen": {"CodeGen": r"clang::(CodeGen|BackendConsumer)"},
    "Optimizer": {
        "Transforms/Scalar": r"InstCombin|GVN|SimplifyCFG|MemCpyOpt|SROA|LICM|DCEPass",
        "Transforms/IPO": (
            r"Inliner|Inline(Cost|Advi|Function)|Inlining"
            r"|Attributor|IPSCCP|GlobalOpt"
        ),
        "Transforms/Vectorize": r"LoopVectoriz|SLPVectoriz|BoUpSLP|VPlan",
    },
    "Backend": {
        "CodeGen/SelectionDAG": (
            r"SelectionDAG|DAGCombin|DAGTypeLegalizer" r"|SDNode|SDValue|TargetLowering"
        ),
        "CodeGen/RegAlloc": r"RAGreedy|RegAlloc|LiveInterval|Machine(Register|Instr)",
        "MC": r"llvm::(MC|ELF|AsmPrinter|X86AsmPrinter|ObjectWriter)",
    },
}
RULES = {n: re.compile(p) for group in GROUPS.values() for n, p in group.items()}


def family(symbol):
    # Avoid counting types that occur only in the parameter list.
    name = symbol.replace("(anonymous namespace)::", "").split("(", 1)[0]
    return next((n for n, pattern in RULES.items() if pattern.search(name)), "Other")


def read_epochs(path, size):
    rows, ends = [], []
    with path.open("rb") as stream:
        magic, domain, ms = struct.unpack("<8sII", stream.read(16))
        if magic != b"PHEPOCH1" or domain != size or not ms:
            raise ValueError("incompatible epoch header")
        while header := stream.read(12):
            end, n = struct.unpack("<QI", header)
            if (ends and end < ends[-1]) or n > size:
                raise ValueError("invalid epoch header")
            row = {}
            previous = -1
            for key, count in struct.iter_unpack("<II", stream.read(8 * n)):
                if not previous < key < size or not count:
                    raise ValueError("invalid sparse histogram")
                row[key] = count
                previous = key
            if len(row) != n:
                raise ValueError("truncated epoch")
            ends.append(end)
            rows.append(row)
    return rows, ends, ms


def norm(row):
    return math.sqrt(sum(x * x for x in row.values()))


def python_scorer(rows, norms):
    def scores(members):
        center = Counter()
        for i in members:
            for j, v in rows[i].items():
                center[j] += v / norms[i]
        length = norm(center)
        return [
            sum(v * center.get(j, 0) for j, v in row.items()) / (norms[i] * length)
            for i, row in enumerate(rows)
        ]

    return scores


def sparse_scorer(rows, norms):
    """Optional sparse matrix implementation for long compilations."""
    import numpy as np
    from scipy.sparse import csr_matrix

    lengths = [len(row) for row in rows]
    columns = np.fromiter((j for row in rows for j in row), dtype=np.int32)
    values = np.fromiter((v for row in rows for v in row.values()), dtype=float)
    values /= np.repeat(norms, lengths)
    matrix = csr_matrix((values, columns, np.cumsum([0, *lengths])))

    def scores(members):
        weights = np.zeros(len(rows))
        weights[members] = 1
        center = matrix.T @ weights
        return ((matrix @ center) / np.sqrt(np.sum(center * center))).tolist()

    return scores


def cluster(rows, k):
    """Spherical k-means on all observed functions, with farthest-first seeds."""
    active = [i for i, row in enumerate(rows) if row]
    if len(active) < k:
        raise ValueError(f"need at least {k} nonempty epochs")
    norms = [norm(row) or 1 for row in rows]
    scores = python_scorer(rows, norms)
    if len(rows) >= 128:
        with suppress(ImportError):
            scores = sparse_scorer(rows, norms)

    # Start with the busiest epoch, then minimize maximum cosine similarity.
    calls = [sum(row.values()) for row in rows]
    # A partial epoch with a handful of calls can be orthogonal to every
    # steady-state vector. Keep it in the fit but prefer full epochs as seeds.
    threshold = sorted(calls[i] for i in active)[len(active) // 2] / 10
    candidates = [i for i in active if calls[i] >= threshold]
    if len(candidates) < k:
        candidates = active
    seeds, dots = [], []
    best = [0.0] * len(rows)
    for _ in range(k):
        seed = min(
            (i for i in candidates if i not in seeds),
            key=lambda i: (round(best[i], 12), -calls[i]),
        )
        seeds.append(seed)
        dots.append(scores([seed]))
        for i in active:
            best[i] = max(best[i], dots[-1][i])

    labels = [0] * len(rows)
    for c, seed in enumerate(seeds):
        labels[seed] = c
    for iteration in range(30):
        # Prefer the prior label for ties across nearly identical centroids.
        new = labels.copy()
        for i in active:
            new[i] = max(
                range(k), key=lambda c: (round(dots[c][i], 12), c == labels[i])
            )
        sizes = Counter(new[i] for i in active)
        for c in range(k):
            if not sizes[c]:
                i = min(
                    (i for i in active if sizes[new[i]] > 1),
                    key=lambda i: dots[new[i]][i],
                )
                sizes[new[i]] -= 1
                new[i] = c
                sizes[c] += 1
        if iteration and new == labels:
            break
        labels = new
        dots = [scores([i for i in active if labels[i] == c]) for c in range(k)]
    for i, row in enumerate(rows):
        if not row and i:
            labels[i] = labels[i - 1]
    return labels


def rank(row):
    return sorted(row, key=lambda j: (-row[j], j))


def overlaps(groups, limit):
    # Compare only observed functions, excluding any zero-frequency padding.
    hot = {name: set(rank(row)[:limit]) for name, row in groups.items()}
    results = []
    for a, b in combinations(groups, 2):
        x, y = groups[a], groups[b]
        if x and y:
            dot = sum(v * y.get(j, 0) for j, v in x.items())
            results.append(
                {
                    "a": a,
                    "b": b,
                    "jaccard_pct": 100 * len(hot[a] & hot[b]) / len(hot[a] | hot[b]),
                    "cosine": dot / (norm(x) * norm(y)),
                }
            )
    return results


def spectrogram(path, ends, families, labels):
    names = [*RULES, "Other"]
    colors = ["#4178ab", "#e28833", "#44ae78", "#976cbd", "#d85964", "#42bec5"]
    with path.open("w", encoding="utf-8") as svg:

        def emit(line):
            print(line, file=svg)

        emit(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1260 400" '
            'font-family="sans-serif" font-size="13" fill="#23344a">'
        )
        emit('<rect width="1260" height="400" fill="white"/>')
        emit(
            '<text x="10" y="24" font-size="18">Function entries by family'
            "  ·  log(1 + calls) per epoch</text>"
        )
        for i, name in enumerate(["Cluster", *names]):
            emit(f'<text x="10" y="{54 + 24 * i}">{name}</text>')
        peak = math.log1p(max(max(row.values(), default=0) for row in families))
        start = 190
        for i in sorted(set(labels)):
            x = 840 + i * 60
            emit(f'<rect x="{x}" y="10" width="17" height="17" fill="{colors[i]}"/>')
            emit(f'<text x="{x + 23}" y="24">{i}</text>')
        for epoch, row in enumerate(families):
            end, label = ends[epoch], labels[epoch]
            stop = 190 + 1000 * end / max(1, ends[-1])
            box = f'x="{start:.3f}" width="{stop - start:.3f}" height="20"'
            emit(f'<rect {box} y="40" fill="{colors[label]}"/>')
            for i, name in enumerate(names):
                if row[name]:
                    alpha = math.log1p(row[name]) / peak
                    emit(
                        f'<rect {box} y="{64 + 24 * i}" fill="#155786" '
                        f'opacity="{alpha:.3f}"/>'
                    )
            start = stop
        for i in range(6):
            emit(
                f'<text x="{190 + 200 * i}" y="382" text-anchor="middle">'
                f"{ends[-1] * i / 5e9:.3f} s</text>"
            )
        emit("</svg>")


def analyze(directory, out, k, percent):
    keys = [
        v for (v,) in struct.iter_unpack("<I", (directory / "image.keys").read_bytes())
    ]
    names = json.loads((directory / "symbols.json").read_text(encoding="utf-8"))
    if not keys or keys != sorted(set(keys)) or set(names) != set(map(str, keys)):
        raise ValueError("expected sorted unique keys matching symbols.json")
    symbols = [names[str(key)] for key in keys]
    categories = [family(symbol) for symbol in symbols]
    rows, ends, ms = read_epochs(directory / "epochs.bin", len(keys))
    labels = cluster(rows, k)
    clusters = {i: Counter() for i in range(k)}
    groups = {g: Counter() for g in GROUPS}
    groups["Unclassified"] = Counter()
    whole = Counter()
    families = []
    out.mkdir(parents=True, exist_ok=True)
    with (out / "epochs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "epoch",
                "end_ns",
                "cluster",
                "group",
                "calls",
                "active",
                *RULES,
                "Other",
                "top5",
            ]
        )
        for i, row in enumerate(rows):
            label = labels[i]
            calls = Counter()
            for j, count in row.items():
                calls[categories[j]] += count
            families.append(calls)
            votes = {g: sum(calls[n] for n in names) for g, names in GROUPS.items()}
            group = max(votes, key=votes.get) if any(votes.values()) else "Unclassified"
            whole.update(row)
            clusters[label].update(row)
            groups[group].update(row)
            top = heapq.nlargest(5, row, key=row.get)
            details = [[keys[j], row[j], categories[j], symbols[j]] for j in top]
            writer.writerow(
                [
                    i,
                    ends[i],
                    label,
                    group,
                    sum(row.values()),
                    len(row),
                    *(calls[n] for n in RULES),
                    calls["Other"],
                    json.dumps(details),
                ]
            )

    def save(name, values):
        (out / name).write_bytes(struct.pack(f"<{len(values)}I", *values))

    limit = math.ceil(len(keys) * percent / 100)
    order = sorted(range(len(keys)), key=lambda j: (-whole[j], j))
    save("routes.bin", labels)
    save("order.keys", [keys[j] for j in order])
    save("whole.keys", sorted(keys[j] for j in order[:limit]))
    for c, counts in clusters.items():
        # If a cluster is sparse, fill with the hottest unused global probes.
        chosen = rank(counts)[:limit]
        if len(chosen) < limit:
            chosen.extend(
                [j for j in order[:limit] if j not in counts][: limit - len(chosen)]
            )
        save(f"phase-{c}.keys", sorted(keys[j] for j in chosen))
    summary = {
        "keys": len(keys),
        "calls": sum(whole.values()),
        "active": len(whole),
        "epochs": len(rows),
        "period_ms": ms,
        "end_ns": ends[-1],
        "clusters": k,
        "percent": percent,
        "subset_size": limit,
        "cluster_epochs": Counter(labels),
        "cluster_active": {c: len(row) for c, row in clusters.items()},
        "cluster_calls": {c: sum(row.values()) for c, row in clusters.items()},
        "cluster_overlap": overlaps(clusters, limit),
        "group_calls": {g: sum(row.values()) for g, row in groups.items()},
        "group_overlap": overlaps(groups, limit),
        "family_calls": sum(families, Counter()),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    spectrogram(out / "spectrogram.svg", ends, families, labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clusters", type=int, choices=[4, 5, 6], default=5)
    parser.add_argument("--percent", type=float, choices=[0.5, 1, 2], default=1)
    args = parser.parse_args()
    try:
        analyze(args.directory, args.out, args.clusters, args.percent)
    except (OSError, ValueError, struct.error) as error:
        parser.error(str(error))
