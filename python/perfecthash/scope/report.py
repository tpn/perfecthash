# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Deterministic text and JSON reports over an append-only trace or mmap."""

from __future__ import annotations

import heapq
import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from itertools import groupby, pairwise

from perfecthash.scope.demangle import (
    SYMBOL_MODES,
    SymbolMode,
    describe_symbol,
)
from perfecthash.ui.phscope_io import EpochMeta, ScopeArtifact, summarize


def _epochs(trace: ScopeArtifact) -> list[EpochMeta]:
    # Fix the end once, even if a live producer continues publishing.
    return [trace.meta(i) for i in range(len(trace))]


def _metrics(epochs: Sequence[EpochMeta]) -> dict[str, int | float]:
    divisor = max(1, len(epochs))
    return {
        **asdict(summarize(epochs)),
        "epochs": len(epochs),
        "total_events": sum(e.total_events for e in epochs),
        "mean_entropy_bits": sum(e.entropy_bits for e in epochs) / divisor,
        "mean_ideal_packed_pages_4k": sum(e.ideal_packed_pages_4k for e in epochs)
        / divisor,
    }


@dataclass(frozen=True, slots=True)
class _Spike:
    epoch: int
    start_ns: int
    phase_id: int
    ordinal: int
    module: str
    symbol: str
    qualified_symbol: str
    signature_symbol: str
    display_symbol: str
    entry_va: str
    count: int
    prior_ema: float
    delta: float


def _spikes(
    trace: ScopeArtifact,
    epochs: Sequence[EpochMeta],
    top: int,
    symbols: SymbolMode = "qualified",
) -> list[_Spike]:
    def candidates() -> Iterator[tuple[float, int, int, int, float]]:
        # Retaining only the winner of each epoch would miss simultaneous
        # spikes. Advance each active ordinal's EMA lazily over zero counts.
        alpha = 2 / 61
        state: dict[int, tuple[int, float]] = {}
        for i in range(len(epochs)):
            for ordinal, count in trace.counts(i).items():
                last, mean = state.get(ordinal, (i - 1, 0.0))
                prior = mean * (1 - alpha) ** (i - last - 1)
                state[ordinal] = (i, prior * (1 - alpha) + alpha * count)
                if count > prior:
                    yield count - prior, -i, -ordinal, count, prior

    result = []
    for delta, neg_i, neg_o, count, prior in heapq.nlargest(top, candidates()):
        i, o = -neg_i, -neg_o
        fn = trace.functions[o]
        info = describe_symbol(fn.symbol)
        result.append(
            _Spike(
                i,
                epochs[i].start_ns,
                epochs[i].phase_id,
                o,
                trace.modules[fn.module_index].name,
                info.raw,
                info.qualified,
                info.signature,
                info.get(symbols),
                hex(fn.entry_va),
                count,
                prior,
                delta,
            )
        )
    return result


_MD_CODE_META = frozenset("<>[]`*")


def _cell(name: str) -> str:
    text = "".join(c if c.isprintable() else " " for c in name)
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _symbol_cell(name: str) -> str:
    text = "".join(c if c.isprintable() else " " for c in name)
    if text and any(c in _MD_CODE_META for c in text):
        # Wrap C++ template `<int>`, `operator[](int)` and local-scope backtick
        # names in an N+1-backtick CommonMark code span so Markdown renderers
        # never parse `<int>` as HTML or `[](int)` as an empty link, while
        # leaving ordinary symbols and module names plain.
        runs = [len(m.group(0)) for m in re.finditer(r"`+", text)]
        fence = "`" * (max(runs, default=0) + 1)
        escaped = text.replace("|", "\\|")
        if escaped.startswith("`") or escaped.endswith("`"):
            return f"{fence} {escaped} {fence}"
        return f"{fence}{escaped}{fence}"
    return _cell(name)


def summary(
    trace: ScopeArtifact,
    top: int = 20,
    fmt: str = "markdown",
    *,
    symbols: SymbolMode = "qualified",
) -> str:
    """Rank positive spikes and strongest adjacent shifts, including unlabeled runs."""
    if top < 1:
        raise ValueError("top must be positive")
    if fmt not in ("markdown", "json"):
        raise ValueError("expected markdown or json")
    if symbols not in SYMBOL_MODES:
        raise ValueError("expected qualified, signature or raw symbols")
    epochs = _epochs(trace)
    metrics = _metrics(epochs)
    phases = []
    for phase, group in groupby(epochs, key=lambda e: e.phase_id):
        span = list(group)
        phases.append(
            {"phase_id": phase, "start_ns": span[0].start_ns, **_metrics(span)}
        )

    # Empty epochs have cosine zero by definition. They are not transitions.
    active = (i for i, e in enumerate(epochs) if e.active_functions)
    boundaries = (
        (a, b)
        for a, b in pairwise(active)
        if epochs[a].phase_id != epochs[b].phase_id
        or (len(phases) == 1 and epochs[b].adjacent_cosine < 1)
    )
    shifts = heapq.nsmallest(
        top, boundaries, key=lambda pair: epochs[pair[1]].adjacent_cosine
    )
    transitions = [
        {
            "epoch": i,
            "start_ns": epochs[i].start_ns,
            "from_phase": epochs[previous].phase_id,
            "to_phase": epochs[i].phase_id,
            "adjacent_cosine": epochs[i].adjacent_cosine,
        }
        for previous, i in shifts
    ]
    spikes = _spikes(trace, epochs, top, symbols)
    if fmt == "json":
        return json.dumps(
            {
                **metrics,
                "flags": trace.flags,
                "phases": phases,
                "transitions": transitions,
                "spikes": [asdict(s) for s in spikes],
            },
            indent=2,
            allow_nan=False,
        )

    return "\n".join(
        [
            "# Execution summary",
            "",
            f"{metrics['duration_ns'] / 1e6:.3f} ms · {len(epochs)} epochs · "
            f"{metrics['total_events']:,} events · "
            f"mean Shannon entropy {metrics['mean_entropy_bits']:.3f} bits",
            "",
            f"4 KiB pages per epoch · {metrics['mean_active_pages_4k']:.2f} active "
            f"vs {metrics['mean_ideal_packed_pages_4k']:.2f} ideally packed · "
            f"ScatterRatio {metrics['mean_scatter_ratio']:.2f} mean, "
            f"{metrics['p95_scatter_ratio']:.2f} p95",
            "",
            "## Runtime phases",
            "",
            "| Phase | Start (ms) | Duration (ms) | Events | Bits | Mean scatter |",
            "|---:|---:|---:|---:|---:|---:|",
            *(
                f"| {p['phase_id']} | {p['start_ns']/1e6:.3f} | "
                f"{p['duration_ns']/1e6:.3f} | {p['total_events']:,} | "
                f"{p['mean_entropy_bits']:.3f} | {p['mean_scatter_ratio']:.2f} |"
                for p in phases
            ),
            "",
            "## Strongest transitions",
            "",
            "| Epoch | Start (ms) | From phase | To phase | Adjacent cosine |",
            "|---:|---:|---:|---:|---:|",
            *(
                f"| {t['epoch']} | {t['start_ns']/1e6:.3f} | {t['from_phase']} | "
                f"{t['to_phase']} | {t['adjacent_cosine']:.4f} |"
                for t in transitions
            ),
            "",
            "## Hitch spikes",
            "",
            "| Epoch | Start (ms) | Module | Function | Count | EMA | Count - EMA |",
            "|---:|---:|---|---|---:|---:|---:|",
            *(
                f"| {s.epoch} | {s.start_ns/1e6:.3f} | {_cell(s.module)} | "
                f"{_symbol_cell(s.display_symbol) or s.entry_va} | {s.count:,} | "
                f"{s.prior_ema:.2f} | {s.delta:.2f} |"
                for s in spikes
            ),
        ]
    )


def diff(before: ScopeArtifact, after: ScopeArtifact, fmt: str = "markdown") -> str:
    """Compare wall time and code-page locality without materializing waterfalls."""
    if fmt not in ("markdown", "json"):
        raise ValueError("expected markdown or json")
    first, second = _metrics(_epochs(before)), _metrics(_epochs(after))
    rows = (
        ("duration_ns", "Duration (ms)"),
        ("mean_active_pages_4k", "Active pages (4 KiB), mean"),
        ("p95_active_pages_4k", "Active pages (4 KiB), p95"),
        ("mean_ideal_packed_pages_4k", "Ideal packed pages (4 KiB), mean"),
        ("mean_scatter_ratio", "ScatterRatio, mean"),
        ("p95_scatter_ratio", "ScatterRatio, p95"),
    )
    delta = {key: second[key] - first[key] for key, _ in rows}
    change = {
        key: 100 * delta[key] / first[key] if first[key] else None for key in delta
    }
    if fmt == "json":
        return json.dumps(
            {"before": first, "after": second, "delta": delta, "change_pct": change},
            indent=2,
            allow_nan=False,
        )
    lines = [
        "# Execution diff",
        "",
        "| Metric | Before | After | Delta | Change |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in rows:
        scale = 1e6 if key == "duration_ns" else 1
        pct = change[key]
        relative = f"{pct:+.2f}%" if pct is not None else "n/a"
        lines.append(
            f"| {label} | {first[key]/scale:.3f} | {second[key]/scale:.3f} | "
            f"{delta[key]/scale:+.3f} | {relative} |"
        )
    return "\n".join(lines)
