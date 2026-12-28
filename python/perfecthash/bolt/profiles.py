# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Map native perf events or portable captures onto one binary's ordinals."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from perfecthash import _telemetry as native
from perfecthash._freethreading import ParallelChunkExecutor
from perfecthash.ui.phscope_io import FunctionRecord, ModuleRecord, ScopeArtifact

from .elf_symbols import Symbol as Symbol
from .elf_symbols import executable_pages, read_symbols

_PERIOD = 10_000_000
_EXACT_HOOK = 1 << 1


@dataclass(frozen=True, slots=True)
class Profile:
    symbols: tuple[Symbol, ...]
    epochs: tuple[Mapping[int, int], ...]
    edges: bytes


def _perf(source: Path, binary: Path, workers: int, mode: str) -> Profile:
    symbols = read_symbols(binary)
    epochs: list[Mapping[int, int]] = []
    # No epoch materialization on the branch-only fdata path. The native
    # CompactPilot index and worker-local edge tables do the aggregation.
    with (
        native.TelemetryIndex(
            (s.va for s in symbols), byte_sizes=(s.size for s in symbols)
        ) as index,
        native.TelemetrySession(
            index, epoch_period_ns=_PERIOD if mode == "temporal-phase" else 0
        ) as session,
    ):
        edges = native.ingest_perf_data(
            session, source, module_path=binary.resolve(), workers=workers
        )
        if mode != "fdata" or not edges:
            epoch = session.poll_epoch()
            if epoch is None:
                # Untimed profiles and period=0 require explicit retirement.
                session.rotate_epoch(0, _PERIOD)
                epoch = session.poll_epoch()
            while epoch is not None:
                counts = {i: n for i, n in enumerate(epoch.counts) if n}
                epochs.append(MappingProxyType(counts))
                epoch = session.poll_epoch(len(epochs))
    return Profile(symbols, tuple(epochs), edges.data)


def _pe64(binary: Path) -> bool:
    with binary.open("rb") as stream:
        header = stream.read(64)
        if not header.startswith(b"MZ"):
            return False
        if len(header) == 64:
            stream.seek(int.from_bytes(header[60:64], "little"))
            pe = stream.read(26)
            if pe.startswith(b"PE\0\0") and pe[24:] == b"\x0b\x02":
                return True
        raise ValueError("expected PE32+ image")


def _module(scope: ScopeArtifact, binary: Path, pe: bool) -> int:
    def key(name: str) -> str:
        name = name.replace("\\", "/")
        return name.casefold() if pe else name

    paths = {key(str(binary.absolute())), key(str(binary.resolve()))}
    basenames = {path.rsplit("/", 1)[-1] for path in paths}
    names = [key(module.name) for module in scope.modules]
    candidates = [i for i, name in enumerate(names) if name in paths]
    if not candidates:
        candidates = [
            i for i, name in enumerate(names) if name.rsplit("/", 1)[-1] in basenames
        ]
    if not candidates and len(scope.modules) == 1 and not scope.modules[0].name:
        return 0
    if len(candidates) != 1:
        raise ValueError(f"expected one module named {binary.name} in capture")
    return candidates[0]


def _elf_translation(
    binary: Path,
    module: ModuleRecord,
    functions: tuple[FunctionRecord, ...],
    symbols: tuple[Symbol, ...],
    exact_hook: bool,
) -> dict[int, int]:
    """Establish one load bias for the module, including duplicate local names."""
    address = {s.va: i for i, s in enumerate(symbols)}
    names: dict[str, int] = {}
    for i, symbol in enumerate(symbols):
        for pair in symbol.spellings():
            for name in pair:
                if names.setdefault(name, i) != i:
                    names[name] = -1

    # Unique names anchor relocated subsets. Otherwise BaseVa may be
    # the loader base, a mapped executable segment (HookShim), or the
    # first indexed function (native). Reject ambiguous translations.
    biases = {
        f.entry_va - symbols[i].va
        for f in functions
        if (i := names.get(f.symbol, -1)) >= 0
    }
    if not biases and functions:
        first = min(f.entry_va for f in functions)
        biases.add(0)
        if module.base_va < first:
            biases.add(module.base_va)
        # A native subset's first entry can itself be page-aligned.
        # Only a hook capture identifies such an entry as a mapping.
        if (
            (exact_hook or module.base_va < first)
            and module.base_va
            and module.base_va % 4096 == 0
        ):
            mapped = {module.base_va - va for va in executable_pages(binary)}
            if exact_hook and mapped:
                # HookShim records /proc/self/maps, even when subtracting
                # BaseVa alone would match a different same-named local.
                biases = mapped
            else:
                biases.update(mapped)
        if module.base_va == first and len(functions) == len(symbols):
            biases.add(first - symbols[0].va)

        def matches(fn: FunctionRecord, bias: int) -> bool:
            ordinal = address.get(fn.entry_va - bias)
            return ordinal is not None and (
                not fn.symbol
                or any(fn.symbol in pair for pair in symbols[ordinal].spellings())
            )

        biases = {b for b in biases if all(matches(f, b) for f in functions)}
    if len(biases) != 1:
        raise ValueError("cannot determine a consistent ELF load bias for capture")
    bias = biases.pop()
    translation = {}
    for row, fn in enumerate(functions, module.first_func_ordinal):
        ordinal = address.get(fn.entry_va - bias)
        if ordinal is None:
            continue
        symbol = symbols[ordinal]
        if not fn.symbol or any(fn.symbol in pair for pair in symbol.spellings()):
            translation[row] = ordinal
    return translation


def _scope(source: Path, binary: Path, workers: int, mode: str) -> Profile:
    pe = _pe64(binary)
    if pe and mode == "fdata":
        raise ValueError("BOLT fdata requires an ELF binary")
    with ScopeArtifact.open(source) as scope:
        module = _module(scope, binary, pe)
        record = scope.modules[module]
        start = record.first_func_ordinal
        functions = scope.functions[start : start + record.function_count]
        # PE symbols come from the capture's PDB/map resolution. The linked
        # image itself normally contains no COFF function symbol table.
        if pe:
            symbols = tuple(
                Symbol(f.symbol, f.entry_va, f.byte_size, f.symbol) for f in functions
            )
            translation = {start + i: i for i, s in enumerate(symbols) if s.name}
        else:
            symbols = read_symbols(binary)
            translation = _elf_translation(
                binary, record, functions, symbols, bool(scope.flags & _EXACT_HOOK)
            )
            if mode != "fdata":
                # A folded function can be ordered by its recorded alias
                # even if the canonical BOLT profile uses a different name.
                selected = list(symbols)
                for row, ordinal in translation.items():
                    name = scope.functions[row].symbol
                    symbol = symbols[ordinal]
                    for raw, unique in symbol.aliases:
                        if name in (raw, unique):
                            selected[ordinal] = replace(symbol, name=raw)
                            break
                symbols = tuple(selected)

        def translate(epoch: int) -> Mapping[int, int]:
            row: Counter[int] = Counter()
            for key, count in scope.counts(epoch).items():
                if count and key in translation:
                    row[translation[key]] += count
            return MappingProxyType(dict(row))

        with ParallelChunkExecutor(workers) as pool:
            epochs = tuple(pool.map(translate, range(len(scope))))
    return Profile(symbols, epochs, b"")


def load_profile(
    source: Path, binary: Path, workers: int, *, mode: str = "temporal-phase"
) -> Profile:
    if not 1 <= workers <= 64:
        raise ValueError("expected 1 to 64 workers")
    if mode not in ("fdata", "frequency", "temporal-phase"):
        raise ValueError(f"unknown profile mode: {mode}")
    with source.open("rb") as stream:
        magic = stream.read(8)
    if magic == b"PERFILE2":
        profile = _perf(source, binary, workers, mode)
    elif magic == b"PHSCOPE1":
        profile = _scope(source, binary, workers, mode)
    else:
        raise ValueError("expected uncompressed perf.data or PHSCOPE1 input")
    if not profile.edges and not any(profile.epochs):
        raise ValueError(f"no samples mapped to {binary}, check image and path")
    return profile
