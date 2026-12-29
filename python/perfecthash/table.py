# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Build perfect hash tables in process and look up keys through native code."""

from __future__ import annotations

from collections.abc import Buffer, Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self, overload

from pydantic import BaseModel, ConfigDict, model_validator

from .hash_functions import GoodHashFunction
from .online._batch import Keys, Out
from .online.jit import (
    PH_ONLINE_JIT_BACKEND_AUTO,
    PH_ONLINE_JIT_BACKEND_LLVM_JIT,
    PH_ONLINE_JIT_BACKEND_RAWDOG_JIT,
    CpuAffinityRecommendation,
    DownsizePlan128,
    OnlineJitTable,
    _resolve_fast_range,
    build_jit_table,
)


class TableBackend(StrEnum):
    """Code generator for a table's scalar and batch lookups.

    ``Auto`` tries RawDog first and can fall back to portable lookup code.
    ``RawdogJit`` and ``LlvmJit`` raise if that backend cannot compile the
    table. ``LlvmJit`` needs a library built with LLVM and supports only
    classic Chm01 tables.
    """

    Auto = "auto"
    RawdogJit = "rawdog_jit"
    LlvmJit = "llvm_jit"


class TableAlgorithm(StrEnum):
    """Table construction algorithm.

    ``Chm01`` returns the sorted rank of each build key, or its input position
    with ``preserve_order=True``. ``PilotMphf`` (CompactPilot) stores about
    2.7 bits per key for large sets and chooses its own slot order.
    """

    Chm01 = "chm01"
    PilotMphf = "pilot_mphf"


_ALGORITHM_ALIASES: dict[str, TableAlgorithm] = {
    "chm01": TableAlgorithm.Chm01,
    "chm": TableAlgorithm.Chm01,
    "pilot_mphf": TableAlgorithm.PilotMphf,
    "pilot-mphf": TableAlgorithm.PilotMphf,
    "pilotmphf": TableAlgorithm.PilotMphf,
    "pilot": TableAlgorithm.PilotMphf,
    "compact_pilot": TableAlgorithm.PilotMphf,
    "compact-pilot": TableAlgorithm.PilotMphf,
    "compactpilot": TableAlgorithm.PilotMphf,
    "ptrhash": TableAlgorithm.PilotMphf,
}


def normalize_table_algorithm(value: TableAlgorithm | str) -> TableAlgorithm:
    """Resolve an algorithm name or alias such as ``chm``, ``pilot`` or ``ptrhash``.

    Raises:
        ValueError: The name is not a known algorithm or alias.
    """
    if isinstance(value, TableAlgorithm):
        return value
    alias = _ALGORITHM_ALIASES.get(value.strip().lower())
    if alias is not None:
        return alias
    return TableAlgorithm(value)


_BACKEND_TO_NATIVE: dict[TableBackend, int] = {
    TableBackend.Auto: PH_ONLINE_JIT_BACKEND_AUTO,
    TableBackend.RawdogJit: PH_ONLINE_JIT_BACKEND_RAWDOG_JIT,
    TableBackend.LlvmJit: PH_ONLINE_JIT_BACKEND_LLVM_JIT,
}

_NATIVE_TO_BACKEND: dict[int, TableBackend] = {
    PH_ONLINE_JIT_BACKEND_AUTO: TableBackend.Auto,
    PH_ONLINE_JIT_BACKEND_RAWDOG_JIT: TableBackend.RawdogJit,
    PH_ONLINE_JIT_BACKEND_LLVM_JIT: TableBackend.LlvmJit,
}


class BuildTableOptions(BaseModel):
    """Frozen, validated set of :func:`build_table` keyword arguments.

    Pass a saved configuration with ``build_table(keys, **options.model_dump())``.
    The model resolves the FastRange default for the selected algorithm,
    backend and bank options. Use ``model_dump(exclude_unset=True)`` to retain
    automatic layout selection when targeting an older native library.
    """

    model_config = ConfigDict(frozen=True)

    algorithm: TableAlgorithm = TableAlgorithm.Chm01
    hash_function: GoodHashFunction = GoodHashFunction.XorShiftMultiplyRX
    backend: TableBackend = TableBackend.Auto
    preserve_order: bool = False
    keys_are_sorted: bool = False
    bipartite: bool = False
    fast_range: bool = True
    bank1_ratio: float | None = None
    bank2_ratio: float | None = None
    asymmetry_preset: str | None = None
    cache_skew: bool | None = None
    disable_odd_seeds: bool = False
    prefetch: bool = False
    pilot_aes: bool = False
    pilot_try_low64: bool = False
    pilot_try_fold: bool = False
    large_pages: bool | None = None
    deep_prefetch_batch: bool = True
    exact: bool = True
    vector_width: int = 16
    key_size_bytes: Literal[4, 8, 16] = 4
    library_path: Path | None = None

    @model_validator(mode="after")
    def _resolve_layout(self) -> Self:
        fast_range = _resolve_fast_range(
            self.fast_range if "fast_range" in self.model_fields_set else None,
            compact_pilot=self.algorithm == TableAlgorithm.PilotMphf,
            llvm_jit=self.backend == TableBackend.LlvmJit,
            bipartite=self.bipartite,
            custom_sizing=any(
                value is not None
                for value in (
                    self.bank1_ratio,
                    self.bank2_ratio,
                    self.asymmetry_preset,
                    self.cache_skew,
                )
            ),
        )
        object.__setattr__(self, "fast_range", fast_range)
        return self


class Table:
    """A solved table that owns its native context and compiled lookup code.

    Create one with :func:`build_table` and close it with a ``with`` block or
    :meth:`close`. Several threads may query one open table if each supplies
    its own output buffer. Finish those queries before closing the table.

    Attributes:
        algorithm: Construction algorithm.
        backend: Backend that compiled the lookup, or ``Auto`` if the table
            uses portable lookup code.
        hash_function: Requested Chm01 hash. CompactPilot ignores it.
        library_path: Native library that built the table.
        preserve_order: Whether slots follow the input order.
        bipartite: Whether the two hashes use separate vertex banks.
        fast_range: Whether FastRange maps hashes into those banks.
        disable_odd_seeds: Whether the solver used raw random multipliers.
        prefetch: Whether batch prefetch was requested.
        vector_width: Effective logical batch width in keys.
    """

    def __init__(
        self,
        impl: OnlineJitTable,
        *,
        algorithm: TableAlgorithm = TableAlgorithm.Chm01,
        backend: TableBackend,
        bipartite: bool = False,
        fast_range: bool = False,
        disable_odd_seeds: bool = False,
        prefetch: bool = False,
    ) -> None:
        self._impl = impl
        self.algorithm = algorithm
        self.backend = backend
        self.hash_function = impl.hash_function
        self.library_path = impl.library_path
        self.preserve_order = impl.preserve_order
        self.bipartite = bipartite or fast_range
        self.fast_range = fast_range
        self.disable_odd_seeds = disable_odd_seeds
        self.prefetch = prefetch
        self.vector_width = impl.effective_vector_width

    @property
    def key_count(self) -> int:
        """Number of keys used to build the table."""
        return self._impl.key_count

    @property
    def table_size_bytes(self) -> int:
        """Index size in bytes, excluding exact lookup entries and code."""
        return self._impl.table_size_bytes

    @property
    def bits_per_key(self) -> float:
        """Index size in bits divided by :attr:`key_count`."""
        return self._impl.bits_per_key

    def recommended_cpu_affinity(self) -> CpuAffinityRecommendation:
        """Return read-only cache topology and recommended worker CPU placement.

        Never alters process or thread affinity. On dual-CCD AMD 3D V-Cache
        systems, tables whose index fits in per-core L2 recommend the
        higher-clocked Frequency CCD while larger tables recommend the larger
        3D V-Cache CCD.
        """
        return self._impl.recommended_cpu_affinity()

    def close(self) -> None:
        """Release the native table and context. Repeated calls have no effect."""
        self._impl.close()

    def get_downsize_plan128(self) -> DownsizePlan128 | None:
        """Return the projection used for 128-bit keys, or None for direct AES.

        The result reflects any fallback after a speculative projection
        collided. The projection alone cannot establish membership.
        """
        return self._impl.get_downsize_plan128()

    def find128(self, key: int) -> int:
        """Check both limbs on a 128-bit table and return the slot or 0xFFFFFFFF.

        Requires ``exact=True``. For a batch, use :meth:`lookup_exact_many`.
        """
        return self._impl.find128(key)

    def index(self, key: int) -> int:
        """Return the slot for one build key without checking membership.

        A key outside the build set can return another key's slot or a value
        outside ``range(key_count)``. Use :meth:`lookup_exact_many` when a key
        may be absent.
        """
        return self._impl.index(key)

    @overload
    def index_many(self, keys: Keys, *, out: None = None) -> list[int]: ...

    @overload
    def index_many(self, keys: Keys, *, out: Out) -> Out: ...

    def index_many(
        self, keys: Keys, *, out: Buffer | None = None
    ) -> list[int] | Buffer:
        """Return unchecked slots for a batch of build keys.

        A buffer of keys must be one-dimensional, contiguous, aligned and
        match the table's key width. An iterable of integers is packed first.

        Args:
            keys: Native uint32 or uint64 buffer, or an iterable of integers.
                For 128-bit keys supply an iterable of unsigned Python integers.
            out: Writable uint32 buffer with at least one element per key. It
                must not overlap ``keys``.

        Returns:
            A list of slots, or ``out`` itself when supplied.
        """
        return self._impl.index_many(keys, out=out)

    @overload
    def index_batch_streaming(self, keys: Keys, *, out: None = None) -> list[int]: ...

    @overload
    def index_batch_streaming(self, keys: Keys, *, out: Out) -> Out: ...

    def index_batch_streaming(
        self, keys: Keys, *, out: Buffer | None = None
    ) -> list[int] | Buffer:
        """Index known 32-bit members with a 64-key prefetch lead on Bank 2.

        Buffer rules match :meth:`index_many`. Only asymmetric FastRange CHM
        tables support this per-call hint. Short batches use direct loads.
        """
        return self._impl.index_batch_streaming(keys, out=out)

    @overload
    def lookup_exact_many(self, keys: Keys, *, out: None = None) -> list[int]: ...

    @overload
    def lookup_exact_many(self, keys: Keys, *, out: Out) -> Out: ...

    def lookup_exact_many(
        self, keys: Keys, *, out: Buffer | None = None
    ) -> list[int] | Buffer:
        """Return verified slots, with ``0xFFFFFFFF`` for each absent key.

        The lookup compares the full original key. Buffer rules match
        :meth:`index_many`.

        Raises:
            NotImplementedError: The table was built with ``exact=False`` or
                the native library cannot verify this table.
        """
        return self._impl.lookup_exact_many(keys, out=out)

    def index_into(
        self,
        keys: Sequence[int] | Iterable[int] | Buffer,
        out: Buffer,
    ) -> int:
        """Write unchecked slots to ``out`` and return the number of keys.

        Buffer rules match :meth:`index_many`. Elements of ``out`` past the
        returned count keep their previous values.
        """
        return self._impl.index_into(keys, out)

    def __enter__(self) -> Table:
        return self

    def __exit__(self, *args: object) -> None:
        del args
        self.close()


def build_table(
    keys: Sequence[int] | Iterable[int] | Buffer,
    *,
    algorithm: TableAlgorithm | str = TableAlgorithm.Chm01,
    hash_function: GoodHashFunction | str = GoodHashFunction.XorShiftMultiplyRX,
    backend: TableBackend | str = TableBackend.Auto,
    preserve_order: bool = False,
    keys_are_sorted: bool = False,
    bipartite: bool = False,
    fast_range: bool | None = None,
    bank1_ratio: float | None = None,
    bank2_ratio: float | None = None,
    asymmetry_preset: str | None = None,
    cache_skew: bool | None = None,
    disable_odd_seeds: bool = False,
    prefetch: bool = False,
    pilot_aes: bool = False,
    pilot_try_low64: bool = False,
    pilot_try_fold: bool = False,
    large_pages: bool | None = None,
    deep_prefetch_batch: bool = True,
    exact: bool = True,
    vector_width: int = 16,
    key_size_bytes: Literal[4, 8, 16] = 4,
    library_path: str | Path | None = None,
) -> Table:
    """Build a perfect hash table and compile its lookup code.

    Args:
        keys: Distinct unsigned keys as a contiguous native buffer or an
            iterable of integers.
        algorithm: ``chm01`` or ``pilot_mphf`` (CompactPilot).
        hash_function: Curated Chm01 hash, default ``XorShiftMultiplyRX``.
            CompactPilot ignores it.
        backend: ``auto``, ``rawdog_jit`` or ``llvm_jit``.
        preserve_order: Return each key's input position. Chm01 only.
        keys_are_sorted: Skip sorting input that is already ascending.
        bipartite: Select Bipartite Pow2 when FastRange is omitted.
        fast_range: Use FastRange banks (the Chm01 default). Both banked
            layouts permit key zero. Set ``False`` for Classic Pow2.
            CompactPilot, the LLVM JIT and legacy constructors without
            extended flags automatically omit FastRange.
        bank1_ratio: First bank elements per key.
        bank2_ratio: Second bank elements per key. The solver derives a
            missing ratio from the other one.
        asymmetry_preset: ``Auto``, ``L1``, ``L2`` or ``L3`` bank sizing.
            Mutually exclusive with the bank ratios.
        cache_skew: Override automatic skew for custom sizing or a first
            bank larger than 32 KiB. Any explicit value selects FastRange.
        disable_odd_seeds: Draw raw Chm01 multipliers.
        prefetch: Request software prefetch for batch index calls.
        pilot_aes: Select the CPU-only AES mapping for CompactPilot.
        pilot_try_low64: Try projecting 128-bit CompactPilot keys onto the
            low word first. A collision triggers the normal planner.
        pilot_try_fold: Try folding both words first. Select at most one of
            this option, ``pilot_try_low64`` and ``pilot_aes``.
        large_pages: Request large pages (``True``) or ordinary pages
            (``False``). The default follows native policy and is required
            for 128-bit CompactPilot.
        deep_prefetch_batch: Try 32-key lookahead for CompactPilot when
            ``vector_width`` is 0 or 16.
        exact: Enable :meth:`Table.lookup_exact_many` and :meth:`Table.find128`.
            Verification adds 8 bytes per 32-bit key or 16 bytes per 64-bit
            key. Wide tables always retain the original 128-bit keys.
        vector_width: Logical batch width: 0 (automatic), 1, 2, 4, 8 or 16.
        key_size_bytes: Input key width, 4, 8 or 16. For width 16 use an
            iterable of unsigned Python integers.
        library_path: Native library to load in place of the default search.

    Returns:
        An open table. Close it after the last lookup.

    Raises:
        ValueError: A key, buffer or option combination is invalid.
        NotImplementedError: The native library lacks a requested feature.
        RuntimeError: The library is missing, or native construction or
            compilation fails. Native failures include the HRESULT.
    """
    normalized_algorithm = normalize_table_algorithm(algorithm)
    normalized_hash_function = (
        hash_function
        if isinstance(hash_function, GoodHashFunction)
        else GoodHashFunction(hash_function)
    )
    normalized_backend = (
        backend if isinstance(backend, TableBackend) else TableBackend(backend)
    )
    normalized_library_path = (
        library_path
        if library_path is None or isinstance(library_path, Path)
        else Path(library_path)
    )

    is_pilot = normalized_algorithm == TableAlgorithm.PilotMphf
    options = BuildTableOptions(
        algorithm=normalized_algorithm,
        hash_function=normalized_hash_function,
        backend=normalized_backend,
        preserve_order=preserve_order,
        keys_are_sorted=keys_are_sorted,
        bipartite=bipartite,
        **({"fast_range": fast_range} if fast_range is not None else {}),
        bank1_ratio=bank1_ratio,
        bank2_ratio=bank2_ratio,
        asymmetry_preset=asymmetry_preset,
        cache_skew=cache_skew,
        disable_odd_seeds=disable_odd_seeds,
        prefetch=prefetch,
        pilot_aes=pilot_aes,
        pilot_try_low64=pilot_try_low64,
        pilot_try_fold=pilot_try_fold,
        large_pages=large_pages,
        deep_prefetch_batch=deep_prefetch_batch,
        exact=exact,
        vector_width=vector_width,
        key_size_bytes=key_size_bytes,
        library_path=normalized_library_path,
    )

    native_backend = _BACKEND_TO_NATIVE.get(options.backend)
    if native_backend is None:
        raise NotImplementedError(f"Unsupported backend: {options.backend}")

    impl: OnlineJitTable = build_jit_table(
        keys,
        options.hash_function,
        backend_id=native_backend,
        vector_width=options.vector_width,
        preserve_order=options.preserve_order,
        keys_are_sorted=options.keys_are_sorted,
        bipartite=options.bipartite,
        fast_range=options.fast_range if fast_range is not None else None,
        bank1_ratio=options.bank1_ratio,
        bank2_ratio=options.bank2_ratio,
        asymmetry_preset=options.asymmetry_preset,
        cache_skew=options.cache_skew,
        disable_odd_seeds=options.disable_odd_seeds,
        compact_pilot=is_pilot,
        pilot_aes=options.pilot_aes,
        pilot_try_low64=options.pilot_try_low64,
        pilot_try_fold=options.pilot_try_fold,
        large_pages=options.large_pages,
        prefetch=options.prefetch,
        deep_prefetch_batch=options.deep_prefetch_batch,
        exact=options.exact,
        key_size_bytes=options.key_size_bytes,
        library_path=options.library_path,
    )
    resolved_backend = _NATIVE_TO_BACKEND.get(
        impl.effective_backend_id,
        (
            TableBackend.RawdogJit
            if options.backend == TableBackend.Auto
            else options.backend
        ),
    )
    return Table(
        impl,
        algorithm=options.algorithm,
        backend=resolved_backend,
        bipartite=impl.bipartite,
        fast_range=impl.fast_range,
        disable_odd_seeds=options.disable_odd_seeds,
        prefetch=options.prefetch,
    )
