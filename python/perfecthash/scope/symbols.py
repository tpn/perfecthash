# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Resolve loaded images and build a process-wide ASLR-independent index."""

from __future__ import annotations

import ntpath
import os
import struct
import sys
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from itertools import islice
from mmap import ACCESS_READ, mmap
from pathlib import Path
from threading import Lock

from perfecthash import _telemetry as native
from perfecthash._freethreading import ParallelChunkExecutor
from perfecthash._telemetry import TelemetryIndex
from perfecthash.ui import ModuleSummary
from perfecthash.ui.phscope_io import FunctionRecord, ModuleRecord

from ._elf import ElfImage, ElfLayout
from ._pe import PeImage, loaded_images
from .demangle import describe_symbol


@dataclass(frozen=True, slots=True)
class Mapping:
    path: Path
    start: int
    offset: int = 0


@dataclass(frozen=True, slots=True)
class Symbols:
    """Functions use actual process VAs. Normalize PCs only for native lookups."""

    modules: tuple[ModuleRecord, ...]
    functions: tuple[FunctionRecord, ...]
    target_arch: int
    _bases: tuple[int, ...]
    _order: tuple[int, ...]
    _bias: tuple[int, ...]
    unfiltered: Symbols | None = None

    def normalize(self, va: int) -> int:
        """Map a process PC to the equivalent index key, or zero if unmapped."""
        i = bisect_right(self._bases, va) - 1
        if i >= 0:
            module_index = self._order[i]
            if va - self._bases[i] < self.modules[module_index].byte_size:
                return va + self._bias[module_index]
        return 0

    def normalized_index(self) -> TelemetryIndex:
        """Keep build identities and keys stable when the loader moves images.

        The UI, reports and saved artifacts use the original records. The
        normalized index needs just the addresses and sizes for exact entry
        lookups and interior PC resolution, with identical canonical ordinals.
        """
        cache = os.environ.get("PERFECTHASH_CACHE_DIR") or str(
            Path.home() / ".cache" / "perfecthash"
        )
        return TelemetryIndex(
            (fn.entry_va + self._bias[fn.module_index] for fn in self.functions),
            byte_sizes=(fn.byte_size for fn in self.functions),
            build_id=":".join(module.build_id for module in self.modules),
            cache_dir=cache,
        )


def snapshot(pid: int) -> tuple[Mapping, ...]:
    """Copy mappings before starting symbol workers, even for short-lived tasks."""
    if not 0 < pid <= 0xFFFFFFFF:
        raise ValueError("invalid PID")
    if sys.platform == "win32":
        return tuple(Mapping(path, base) for path, base in loaded_images(pid))
    if sys.platform != "linux":
        raise OSError("live module discovery requires Linux or Windows")
    result = []
    for line in Path(f"/proc/{pid}/maps").read_bytes().splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6 or b"x" not in fields[1] or not fields[5].startswith(b"/"):
            continue
        path = Path(os.fsdecode(fields[5].replace(b"\\012", b"\n")))
        result.append(
            Mapping(path, int(fields[0].split(b"-")[0], 16), int(fields[2], 16))
        )
    return tuple(result)


def norm_path(path: Path | str) -> str:
    if sys.platform == "win32":
        return ntpath.normcase(ntpath.normpath(path))
    return os.path.normpath(path)


def select(
    mappings: tuple[Mapping, ...],
    modules: tuple[str, ...],
    *,
    exact: bool = False,
) -> tuple[Mapping, ...]:
    """Accept literal paths from the picker and names or globs from the CLI."""
    if not modules:
        return mappings
    selected: set[Path] = set()
    for module in modules:
        pattern = norm_path(module)
        matches = set()
        for m in mappings:
            path = norm_path(m.path)
            if path == pattern or (
                not exact
                and (
                    fnmatchcase(norm_path(m.path.name), pattern)
                    or fnmatchcase(path, pattern)
                )
            ):
                matches.add(m.path)
        if not matches:
            raise ValueError(f"no loaded module matches {module!r}")
        selected.update(matches)
    return tuple(m for m in mappings if m.path in selected)


type PdbMap = dict[str, tuple[str, bool]]


def pdb_overrides(
    mappings: tuple[Mapping, ...],
    specs: tuple[str, ...],
    *,
    force: bool = False,
    allow_renamed: bool = True,
) -> PdbMap:
    """Map each [MODULE=]PATH to exactly one loaded image."""
    paths = {norm_path(m.path): m.path for m in mappings}
    result: PdbMap = {}
    for spec in specs:
        module, sep, pdb = spec.partition("=")
        if not sep:
            pdb = spec
        if not pdb or (sep and not module):
            raise ValueError("expected --pdb [MODULE=]PATH")
        if sep:
            key = norm_path(module)
            matches = [
                p
                for p, path in paths.items()
                if key in (p, norm_path(path.name), norm_path(path.stem))
            ]
        else:
            stem = norm_path(Path(pdb).stem)
            matches = [p for p, path in paths.items() if norm_path(path.stem) == stem]
            if not matches and allow_renamed:
                matches = [
                    p for p in paths if len(paths) == 1 or p.lower().endswith(".exe")
                ]
        if len(matches) != 1:
            raise ValueError(f"specify one loaded module with --pdb MODULE={pdb}")
        if matches[0] in result:
            raise ValueError(f"duplicate PDB for {paths[matches[0]].name}")
        result[matches[0]] = (pdb, force)
    return result


type _Functions = tuple[tuple[int, int, str], ...]
type _Stat = tuple[int, int, int, int]
type _PdbFiles = tuple[tuple[str, _Stat | None], ...]
type _Key = tuple[str, _Stat, tuple[object, ...]]


@dataclass(frozen=True, slots=True)
class _Module:
    summary: ModuleSummary
    arch: int
    functions: _Functions
    hook_records: tuple[FunctionRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class _Table:
    summary: ModuleSummary
    arch: int
    layout: ElfLayout | None
    sampling_functions: _Functions
    hook_functions: _Functions
    local_pdbs: _PdbFiles = ()
    resolved_pdb_stat: _Stat | None = None
    hook_records: tuple[FunctionRecord, ...] = ()


def _stat_or_none(path: Path | str) -> _Stat | None:
    try:
        stat = os.stat(path)
    except (OSError, ValueError):
        return None
    # A replacement can preserve both timestamp and size.
    return stat.st_mtime_ns, stat.st_size, stat.st_dev, stat.st_ino


def _symbol_paths() -> tuple[str, str]:
    return (
        os.environ.get("PERFECTHASH_SYMBOL_PATH", ""),
        os.environ.get("_NT_SYMBOL_PATH", ""),
    )


def _local_pdbs(summary: ModuleSummary) -> _PdbFiles:
    # Snapshot local candidates before resolution to notice a rebuild or
    # a new higher-priority match. DbgHelp handles symbol-server syntax.
    embedded = summary.embedded_pdb_path
    if not embedded:
        return ()
    leaf = ntpath.basename(embedded)
    paths = [embedded, os.path.join(os.path.dirname(summary.path), leaf)]
    for search in _symbol_paths():
        for directory in search.split(";"):
            if directory and "*" not in directory:
                paths.append(os.path.join(directory, leaf))
    return tuple((path, _stat_or_none(path)) for path in paths)


def _cache_key(path: Path, pdb: tuple[str, bool] | None) -> _Key | None:
    stamp = _stat_or_none(path)
    if stamp is None:
        return None
    lookup: tuple[object, ...] = ()
    if sys.platform == "win32":
        lookup = (native.inspect_pe_debug_info, native.resolve_module_symbols_win)
        if pdb is None:
            lookup += _symbol_paths()
        else:
            lookup += (
                norm_path(os.path.abspath(pdb[0])),
                _stat_or_none(pdb[0]),
                bool(pdb[1]),
            )
    return norm_path(os.path.abspath(path)), stamp, lookup


class SymbolCache:
    """Bounded per-session LRU. Concurrent misses can load independently."""

    def __init__(self, max_entries: int = 64) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._limit = max_entries
        self._entries: OrderedDict[_Key, _Table] = OrderedDict()
        self._lock = Lock()

    def _get(self, key: _Key) -> _Table | None:
        with self._lock:
            table = self._entries.get(key)
            if table is None:
                return None
            self._entries.move_to_end(key)
        if table.layout is None and (
            _stat_or_none(table.summary.resolved_pdb_path) != table.resolved_pdb_stat
            or any(_stat_or_none(path) != stamp for path, stamp in table.local_pdbs)
        ):
            # Another loader may already have replaced this stale entry.
            with self._lock:
                if self._entries.get(key) is table:
                    del self._entries[key]
            return None
        return table

    def _load(
        self, path: Path, mappings: list[Mapping], pdb: tuple[str, bool] | None
    ) -> _Table:
        key = _cache_key(path, pdb)
        if key is None:
            return _read_table(path, mappings, pdb)
        table = self._get(key)
        if table is not None:
            return table

        table = _read_table(path, mappings, pdb, cacheable=True)
        if table.layout is None:
            # Leave failures uncached so dropping a PDB into place works
            # on the next refresh, including after a failed association.
            if table.summary.pdb_status not in ("matched", "forced"):
                return table
            if table.resolved_pdb_stat is None:
                return table
            # Build these during discovery. Allocating a frozen record per
            # function on first attach can itself take tens of milliseconds.
            # A different load base or module index still uses the RVAs.
            table = replace(
                table,
                hook_records=tuple(
                    FunctionRecord(table.summary.base_va + rva, size, 0, name)
                    for rva, size, name in table.hook_functions
                ),
            )
        with self._lock:
            self._entries[key] = table
            self._entries.move_to_end(key)
            if len(self._entries) > self._limit:
                self._entries.popitem(last=False)
        return table


_PDB_STATUS = {
    native.PDB_STATUS_NONE: "none",
    native.PDB_STATUS_MATCHED: "matched",
    native.PDB_STATUS_MISSING: "missing",
    native.PDB_STATUS_MISMATCH: "mismatch",
    native.PDB_STATUS_FORCED: "forced",
}


def _inspect(summary: ModuleSummary) -> ModuleSummary | None:
    try:
        info = native.inspect_pe_debug_info(summary.path)
    except (OSError, ValueError, RuntimeError, OverflowError):
        # Keep the fallback usable, but retry inspection on the next load.
        return None
    return replace(
        summary,
        build_id=info.build_id or summary.build_id,
        codeview_guid=info.codeview_guid,
        codeview_age=info.codeview_age,
        embedded_pdb_path=info.embedded_pdb_path,
        pdb_status="missing" if info.codeview_guid else "none",
    )


def _enrich(
    summary: ModuleSummary, pdb: tuple[str, bool] | None
) -> tuple[ModuleSummary, tuple[native.ResolvedSymbol, ...]]:
    try:
        resolution = native.resolve_module_symbols_win(
            summary.path,
            summary.base_va,
            pdb_path=pdb[0] if pdb else None,
            force_load=pdb[1] if pdb else False,
        )
    except (OSError, ValueError, RuntimeError, OverflowError):
        if pdb:
            raise
        return summary, ()
    status = _PDB_STATUS[resolution.pdb_status]
    summary = replace(
        summary,
        pdb_status=status,
        resolved_pdb_path=resolution.resolved_pdb_path or (pdb[0] if pdb else ""),
    )
    return summary, resolution.symbols if status in ("matched", "forced") else ()


def _read_table(
    path: Path,
    mappings: list[Mapping],
    pdb: tuple[str, bool] | None,
    *,
    cacheable: bool = False,
) -> _Table:
    with path.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as data:
        try:
            image: PeImage | ElfImage
            image = PeImage(data) if data[:2] == b"MZ" else ElfImage(path, data)
        except (struct.error, IndexError, OverflowError) as error:
            raise ValueError(f"invalid executable image: {path.name}") from error
    base = image.base
    if isinstance(image, PeImage) and mappings:
        base = min(image.load_base(m.start, m.offset) for m in mappings)
    summary = ModuleSummary(0, path.name, str(path), base, image.size, image.build_id)
    pe_ranges = None
    local_pdbs: _PdbFiles = ()
    resolved_pdb_stat = None
    if isinstance(image, PeImage) and sys.platform == "win32":
        inspected = _inspect(summary)
        if inspected is None:
            cacheable = False
        else:
            summary = inspected
        if cacheable and pdb is None:
            local_pdbs = _local_pdbs(summary)
        summary, resolved = _enrich(summary, pdb)
        if cacheable and summary.resolved_pdb_path:
            resolved_pdb_stat = _stat_or_none(summary.resolved_pdb_path)
        if summary.pdb_status == "forced":
            # Keep the original patch bounds before merging sampling sizes.
            pe_ranges = image.functions.copy()
        for symbol in resolved:
            size, name = image.functions.get(symbol.rva, (0, ""))
            image.functions[symbol.rva] = (
                symbol.byte_size or size,
                symbol.symbol_name or name,
            )
    elif isinstance(image, ElfImage) and image.has_dwarf:
        summary = replace(summary, pdb_status="dwarf")

    sampling = []
    hooks = []
    for rva, (size, name) in sorted(image.functions.items()):
        function = (rva, size or 16, name)
        sampling.append(function)
        # Neither a sampling fallback nor a forced PDB establishes a patch site.
        if pe_ranges is not None:
            size, _ = pe_ranges.get(rva, (0, ""))
            if size:
                hooks.append((rva, size, name))
        elif size:
            hooks.append(function)
    return _Table(
        replace(
            summary,
            function_count=len(sampling),
            named_function_count=sum(bool(name) for _, _, name in sampling),
        ),
        image.target_arch,
        image.layout if isinstance(image, ElfImage) else None,
        tuple(sampling),
        tuple(hooks),
        local_pdbs,
        resolved_pdb_stat,
    )


def _load(
    path: Path,
    mappings: list[Mapping],
    pdb: tuple[str, bool] | None = None,
    *,
    hook: bool = False,
    cache: SymbolCache | None = None,
) -> tuple[_Module, ...]:
    table = (
        _read_table(path, mappings, pdb)
        if cache is None
        else cache._load(path, mappings, pdb)
    )
    layout = table.layout
    if not mappings:
        bases = [table.summary.base_va]
    elif layout is None:
        bases = sorted({m.start for m in mappings})
    else:
        bases = sorted(
            {
                base
                for m in mappings
                if (base := layout.load_base(m.start, m.offset)) is not None
            }
        )
    return tuple(
        _Module(
            replace(table.summary, name=path.name, path=str(path), base_va=base),
            table.arch,
            table.hook_functions if hook else table.sampling_functions,
            table.hook_records if hook and base == table.summary.base_va else (),
        )
        for base in bases
    )


def _matches_symbol_filter(
    symbol: str,
    *,
    pattern: str,
    literal: str,
    substring: bool,
) -> bool:
    if not symbol:
        return False
    raw = symbol.casefold()
    if substring:
        if literal in raw:
            return True
    elif pattern in raw or fnmatchcase(raw, pattern):
        return True
    # Only decorated C++ or ARM64EC names can differ after demangling.
    if not symbol.startswith(("?", "_Z", "__Z", "#")):
        return False
    info = describe_symbol(symbol)
    for candidate in (info.qualified, info.signature):
        if candidate == symbol:
            continue
        folded = candidate.casefold()
        if substring:
            if literal in folded:
                return True
        elif pattern in folded or fnmatchcase(folded, pattern):
            return True
    return False


def _assemble(
    images: list[_Module], symbol_filter: str = "", max_functions: int | None = None
) -> Symbols:
    modules: list[ModuleRecord] = []
    functions: list[FunctionRecord] = []
    biases = []
    # Give each image a disjoint region in the same order on every launch.
    # Leave key zero unused for misses, and include a page between regions.
    cursor = 4096
    pattern = symbol_filter.casefold()
    # A glob wrapping a literal in stars is exactly a substring search.
    literal = pattern.strip("*")
    substring = (
        pattern.startswith("*")
        and pattern.endswith("*")
        and not any(c in literal for c in "*?[")
    )
    for item in sorted(
        images, key=lambda m: (m.summary.name, m.summary.build_id, m.summary.base_va)
    ):
        image = item.summary
        selected = item.functions
        remaining = None if max_functions is None else max_functions - len(functions)
        if pattern:
            matches = (
                f
                for f in selected
                if _matches_symbol_filter(
                    f[2], pattern=pattern, literal=literal, substring=substring
                )
            )
            selected = tuple(
                matches if remaining is None else islice(matches, remaining)
            )
        elif remaining is not None:
            selected = selected[:remaining]
        if not selected:
            continue
        i = len(modules)
        modules.append(
            ModuleRecord(
                image.base_va,
                image.byte_size,
                image.name,
                image.build_id,
                len(functions),
                len(selected),
            )
        )
        biases.append(cursor - image.base_va)
        cursor += (image.byte_size + 8191) & ~4095
        if i == 0 and not pattern and item.hook_records:
            functions.extend(item.hook_records[: len(selected)])
        else:
            functions.extend(
                FunctionRecord(image.base_va + rva, size, i, name)
                for rva, size, name in selected
            )
        if len(functions) == max_functions:
            break
    if not modules:
        if pattern:
            raise ValueError(f"no functions match {symbol_filter!r}")
        raise ValueError("no executable images with symbols or unwind ranges")
    order = tuple(sorted(range(len(modules)), key=lambda i: modules[i].base_va))
    bases = tuple(modules[i].base_va for i in order)
    return Symbols(
        tuple(modules), tuple(functions), images[0].arch, bases, order, tuple(biases)
    )


def extract(path: Path) -> Symbols:
    """Read ELF64 or x64 PE32+ metadata at the preferred image base."""
    return _assemble(list(_load(path, [])))


def _images(
    mappings: tuple[Mapping, ...],
    workers: int | None,
    pdbs: PdbMap | None,
    *,
    hook: bool = False,
    cache: SymbolCache | None = None,
) -> list[_Module]:
    groups: dict[Path, list[Mapping]] = {}
    for mapping in mappings:
        groups.setdefault(mapping.path, []).append(mapping)

    def load(path: Path) -> tuple[_Module, ...]:
        pdb = pdbs.get(norm_path(path)) if pdbs else None
        try:
            return _load(path, groups[path], pdb, hook=hook, cache=cache)
        except (OSError, ValueError):
            if pdb:
                raise
            # Executable mappings can be non-images, inaccessible or already gone.
            return ()

    with ParallelChunkExecutor(workers) as executor:
        batches = executor.map(load, groups)
    return [image for batch in batches for image in batch]


def list_modules(
    mappings: tuple[Mapping, ...],
    workers: int | None = None,
    *,
    pdbs: PdbMap | None = None,
    cache: SymbolCache | None = None,
) -> tuple[ModuleSummary, ...]:
    """Keep loader order for the picker, even for images without functions."""
    return tuple(
        replace(image.summary, module_index=i)
        for i, image in enumerate(_images(mappings, workers, pdbs, cache=cache))
    )


def resolve(
    mappings: tuple[Mapping, ...],
    workers: int | None = None,
    *,
    pdbs: PdbMap | None = None,
    symbol_filter: str = "",
    max_functions: int | None = None,
    hook: bool = False,
    cache: SymbolCache | None = None,
) -> Symbols:
    """Parse each backing file once, including images with several text segments."""
    if max_functions is not None and max_functions < 1:
        raise ValueError("max_functions must be positive")
    images = _images(mappings, workers, pdbs, hook=hook, cache=cache)
    if pdbs:
        for image in images:
            module = image.summary
            if norm_path(module.path) in pdbs and module.pdb_status not in (
                "matched",
                "forced",
            ):
                raise ValueError(f"PDB {module.pdb_status} for {module.name}")
    result = _assemble(images, symbol_filter, max_functions)
    if not hook and (symbol_filter or max_functions):
        # Interior PCs must still resolve to the innermost entry, even
        # when that function was excluded from the displayed recording.
        result = replace(result, unfiltered=_assemble(images))
    return result


def discover(pid: int, workers: int | None = None) -> Symbols:
    return resolve(snapshot(pid), workers)
