# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Resolve loaded images and build a process-wide ASLR-independent index."""

from __future__ import annotations

import ntpath
import os
import struct
import sys
from bisect import bisect_right
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from mmap import ACCESS_READ, mmap
from pathlib import Path

from perfecthash import _telemetry as native
from perfecthash._freethreading import ParallelChunkExecutor
from perfecthash._telemetry import TelemetryIndex
from perfecthash.ui import ModuleSummary
from perfecthash.ui.phscope_io import FunctionRecord, ModuleRecord

from ._elf import ElfImage
from ._pe import PeImage, loaded_images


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


@dataclass(frozen=True, slots=True)
class _Module:
    summary: ModuleSummary
    arch: int
    functions: tuple[tuple[int, int, str], ...]


_PDB_STATUS = {
    native.PDB_STATUS_NONE: "none",
    native.PDB_STATUS_MATCHED: "matched",
    native.PDB_STATUS_MISSING: "missing",
    native.PDB_STATUS_MISMATCH: "mismatch",
    native.PDB_STATUS_FORCED: "forced",
}


def _enrich(
    image: PeImage, summary: ModuleSummary, pdb: tuple[str, bool] | None, hook: bool
) -> ModuleSummary:
    try:
        info = native.inspect_pe_debug_info(summary.path)
    except (OSError, ValueError, RuntimeError, OverflowError):
        # Inspection is optional, including with older telemetry libraries.
        pass
    else:
        summary = replace(
            summary,
            build_id=info.build_id or summary.build_id,
            codeview_guid=info.codeview_guid,
            codeview_age=info.codeview_age,
            embedded_pdb_path=info.embedded_pdb_path,
            pdb_status="missing" if info.codeview_guid else "none",
        )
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
        return summary
    status = _PDB_STATUS[resolution.pdb_status]
    if status in ("matched", "forced"):
        for symbol in resolution.symbols:
            size, name = image.functions.get(symbol.rva, (0, ""))
            # A mismatching PDB can label a known PE range but cannot
            # establish new patch sites or change their bounds.
            if not hook or status == "matched":
                size = symbol.byte_size or size
            image.functions[symbol.rva] = size, symbol.symbol_name or name
    return replace(
        summary,
        pdb_status=status,
        resolved_pdb_path=resolution.resolved_pdb_path or (pdb[0] if pdb else ""),
    )


def _load(
    path: Path,
    mappings: list[Mapping],
    pdb: tuple[str, bool] | None = None,
    *,
    hook: bool = False,
) -> tuple[_Module, ...]:
    with path.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as data:
        try:
            image: PeImage | ElfImage
            image = PeImage(data) if data[:2] == b"MZ" else ElfImage(path, data)
        except (struct.error, IndexError, OverflowError) as error:
            raise ValueError(f"invalid executable image: {path.name}") from error
    bases = (
        sorted(
            {
                base
                for m in mappings
                if (base := image.load_base(m.start, m.offset)) is not None
            }
        )
        if mappings
        else [image.base]
    )
    if not bases:
        return ()
    summary = ModuleSummary(
        0, path.name, str(path), bases[0], image.size, image.build_id
    )
    if isinstance(image, PeImage) and sys.platform == "win32":
        # The native resolver returns RVAs, reusable for all loaded copies.
        summary = _enrich(image, summary, pdb, hook)
    elif isinstance(image, ElfImage) and image.has_dwarf:
        summary = replace(summary, pdb_status="dwarf")
    # A short fallback range for sampling must never become a patch extent.
    functions = tuple(
        (rva, size or 16, name)
        for rva, (size, name) in sorted(image.functions.items())
        if size or not hook
    )
    return tuple(
        _Module(replace(summary, base_va=base), image.target_arch, functions)
        for base in bases
    )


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
    for item in sorted(
        images, key=lambda m: (m.summary.name, m.summary.build_id, m.summary.base_va)
    ):
        image = item.summary
        selected = item.functions
        if pattern:
            selected = tuple(
                f
                for f in selected
                if (name := f[2].casefold())
                and (pattern in name or fnmatchcase(name, pattern))
            )
        if max_functions is not None:
            selected = selected[: max_functions - len(functions)]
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
) -> list[_Module]:
    groups: dict[Path, list[Mapping]] = {}
    for mapping in mappings:
        groups.setdefault(mapping.path, []).append(mapping)

    def load(path: Path) -> tuple[_Module, ...]:
        pdb = pdbs.get(norm_path(path)) if pdbs else None
        try:
            return _load(path, groups[path], pdb, hook=hook)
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
) -> tuple[ModuleSummary, ...]:
    """Keep loader order for the picker, even for images without functions."""
    return tuple(
        replace(
            image.summary,
            module_index=i,
            function_count=len(image.functions),
            named_function_count=sum(bool(name) for _, _, name in image.functions),
        )
        for i, image in enumerate(_images(mappings, workers, pdbs))
    )


def resolve(
    mappings: tuple[Mapping, ...],
    workers: int | None = None,
    *,
    pdbs: PdbMap | None = None,
    symbol_filter: str = "",
    max_functions: int | None = None,
    hook: bool = False,
) -> Symbols:
    """Parse each backing file once, including images with several text segments."""
    if max_functions is not None and max_functions < 1:
        raise ValueError("max_functions must be positive")
    images = _images(mappings, workers, pdbs, hook=hook)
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
