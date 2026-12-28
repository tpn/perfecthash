# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Resolve loaded images and build a process-wide ASLR-independent index."""

from __future__ import annotations

import os
import struct
import sys
from bisect import bisect_right
from dataclasses import dataclass
from mmap import ACCESS_READ, mmap
from pathlib import Path

from perfecthash._freethreading import ParallelChunkExecutor
from perfecthash._telemetry import TelemetryIndex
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


@dataclass(frozen=True, slots=True)
class _Module:
    name: str
    base: int
    size: int
    build_id: str
    arch: int
    functions: tuple[tuple[int, int, str], ...]


def _load(path: Path, mappings: list[Mapping]) -> tuple[_Module, ...]:
    with path.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as data:
        try:
            image: PeImage | ElfImage
            image = PeImage(data) if data[:2] == b"MZ" else ElfImage(path, data)
        except (struct.error, IndexError, OverflowError) as error:
            raise ValueError(f"invalid executable image: {path.name}") from error
    if not image.functions:
        raise ValueError(f"no functions found in {path.name}")
    bases = (
        {
            base
            for m in mappings
            if (base := image.load_base(m.start, m.offset)) is not None
        }
        if mappings
        else {image.base}
    )
    functions = tuple(
        (rva, size or 16, name) for rva, (size, name) in sorted(image.functions.items())
    )
    return tuple(
        _Module(
            path.name, base, image.size, image.build_id, image.target_arch, functions
        )
        for base in bases
    )


def _assemble(images: list[_Module]) -> Symbols:
    if not images:
        raise ValueError("no executable images with symbols or unwind ranges")
    modules = []
    functions: list[FunctionRecord] = []
    biases = []
    # Give each image a disjoint region in the same order on every launch.
    # Leave key zero unused for misses, and include a page between regions.
    cursor = 4096
    for i, image in enumerate(
        sorted(images, key=lambda m: (m.name, m.build_id, m.base))
    ):
        modules.append(
            ModuleRecord(
                image.base,
                image.size,
                image.name,
                image.build_id,
                len(functions),
                len(image.functions),
            )
        )
        biases.append(cursor - image.base)
        cursor += (image.size + 8191) & ~4095
        functions.extend(
            FunctionRecord(image.base + rva, size, i, name)
            for rva, size, name in image.functions
        )
    order = tuple(sorted(range(len(modules)), key=lambda i: modules[i].base_va))
    bases = tuple(modules[i].base_va for i in order)
    return Symbols(
        tuple(modules), tuple(functions), images[0].arch, bases, order, tuple(biases)
    )


def extract(path: Path) -> Symbols:
    """Read ELF64 or x64 PE32+ metadata at the preferred image base."""
    return _assemble(list(_load(path, [])))


def _try_load(group: tuple[Path, list[Mapping]]) -> tuple[_Module, ...]:
    try:
        return _load(*group)
    except (OSError, ValueError):
        # Executable mappings can be non-images, inaccessible or already gone.
        return ()


def resolve(mappings: tuple[Mapping, ...], workers: int | None = None) -> Symbols:
    """Parse each backing file once, including images with several text segments."""
    groups: dict[Path, list[Mapping]] = {}
    for mapping in mappings:
        groups.setdefault(mapping.path, []).append(mapping)
    with ParallelChunkExecutor(workers) as executor:
        batches = executor.map(_try_load, groups.items())
    return _assemble([image for batch in batches for image in batch])


def discover(pid: int, workers: int | None = None) -> Symbols:
    return resolve(snapshot(pid), workers)
