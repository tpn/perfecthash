# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Map native perf events or portable captures onto one binary's ordinals."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from perfecthash import _telemetry as native
from perfecthash._freethreading import ParallelChunkExecutor
from perfecthash.ui.phscope_io import ScopeArtifact

from .elf_symbols import Symbol as Symbol
from .elf_symbols import read_symbols

_PERIOD = 10_000_000


@dataclass(frozen=True, slots=True)
class Profile:
    symbols: tuple[Symbol, ...]
    epochs: tuple[Mapping[int, int], ...]
    edges: bytes


def _perf(source: Path, binary: Path, workers: int, temporal: bool) -> Profile:
    symbols = read_symbols(binary)
    epochs: list[Mapping[int, int]] = []
    # No epoch materialization on the branch-only fdata path. The native
    # CompactPilot index and worker-local edge tables do the aggregation.
    with (
        native.TelemetryIndex(
            (s.va for s in symbols), byte_sizes=(s.size for s in symbols)
        ) as index,
        native.TelemetrySession(
            index, epoch_period_ns=_PERIOD if temporal else 0
        ) as session,
    ):
        edges = native.ingest_perf_data(
            session, source, module_path=binary.resolve(), workers=workers
        )
        if temporal or not edges:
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
    candidates = []
    for i, module in enumerate(scope.modules):
        name = module.name.replace("\\", "/").rsplit("/", 1)[-1]
        if name == binary.name or (pe and name.casefold() == binary.name.casefold()):
            candidates.append(i)
    if not candidates and len(scope.modules) == 1 and not scope.modules[0].name:
        return 0
    if len(candidates) != 1:
        raise ValueError(f"expected one module named {binary.name} in capture")
    return candidates[0]


def _scope(source: Path, binary: Path, workers: int, temporal: bool) -> Profile:
    pe = _pe64(binary)
    if pe and not temporal:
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
            address = {s.va: i for i, s in enumerate(symbols)}
            names = Counter(s.name for s in symbols)
            by_name = {s.name: i for i, s in enumerate(symbols) if names[s.name] == 1}
            by_name.update((s.bolt_name, i) for i, s in enumerate(symbols))
            translation = {}
            for i, fn in enumerate(functions, start):
                # Accept both link VAs and relocated PIEs. For native traces
                # base_va can also denote the first indexed entry.
                for va in (fn.entry_va, fn.entry_va - record.base_va):
                    ordinal = address.get(va)
                    if ordinal is not None and fn.symbol in (
                        "",
                        symbols[ordinal].name,
                        symbols[ordinal].bolt_name,
                    ):
                        translation[i] = ordinal
                        break
                else:
                    if fn.symbol in by_name:
                        translation[i] = by_name[fn.symbol]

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
    source: Path, binary: Path, workers: int, *, temporal: bool = True
) -> Profile:
    if not 1 <= workers <= 64:
        raise ValueError("expected 1 to 64 workers")
    with source.open("rb") as stream:
        magic = stream.read(8)
    if magic == b"PERFILE2":
        profile = _perf(source, binary, workers, temporal)
    elif magic == b"PHSCOPE1":
        profile = _scope(source, binary, workers, temporal)
    else:
        raise ValueError("expected uncompressed perf.data or PHSCOPE1 input")
    if not profile.edges and not any(profile.epochs):
        raise ValueError(f"no samples mapped to {binary}, check image and path")
    return profile
