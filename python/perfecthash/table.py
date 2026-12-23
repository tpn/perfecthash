from __future__ import annotations

from collections.abc import Buffer, Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal, overload

from pydantic import BaseModel, ConfigDict

from .hash_functions import GoodHashFunction
from .online._batch import Keys, Out
from .online.jit import (
    PH_ONLINE_JIT_BACKEND_AUTO,
    PH_ONLINE_JIT_BACKEND_LLVM_JIT,
    PH_ONLINE_JIT_BACKEND_RAWDOG_JIT,
    OnlineJitTable,
    build_jit_table,
)


class TableBackend(StrEnum):
    Auto = "auto"
    RawdogJit = "rawdog_jit"
    LlvmJit = "llvm_jit"


class TableAlgorithm(StrEnum):
    Chm01 = "chm01"
    PilotMphf = "pilot_mphf"


_ALGORITHM_ALIASES: dict[str, TableAlgorithm] = {
    "chm01": TableAlgorithm.Chm01,
    "chm": TableAlgorithm.Chm01,
    "pilot_mphf": TableAlgorithm.PilotMphf,
    "pilot-mphf": TableAlgorithm.PilotMphf,
    "pilotmphf": TableAlgorithm.PilotMphf,
    "pilot": TableAlgorithm.PilotMphf,
    "ptrhash": TableAlgorithm.PilotMphf,
}


def normalize_table_algorithm(value: TableAlgorithm | str) -> TableAlgorithm:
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
    model_config = ConfigDict(frozen=True)

    algorithm: TableAlgorithm = TableAlgorithm.Chm01
    hash_function: GoodHashFunction = GoodHashFunction.MultiplyShiftR
    backend: TableBackend = TableBackend.Auto
    preserve_order: bool = False
    keys_are_sorted: bool = False
    bipartite: bool = False
    fast_range: bool = False
    bank1_ratio: float | None = None
    bank2_ratio: float | None = None
    asymmetry_preset: str | None = None
    cache_skew: bool | None = None
    disable_odd_seeds: bool = False
    prefetch: bool = False
    deep_prefetch_batch: bool = True
    exact: bool = True
    vector_width: int = 16
    key_size_bytes: Literal[4, 8] = 4
    library_path: Path | None = None


class Table:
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
        return self._impl.key_count

    @property
    def table_size_bytes(self) -> int:
        return self._impl.table_size_bytes

    @property
    def bits_per_key(self) -> float:
        return self._impl.bits_per_key

    def close(self) -> None:
        self._impl.close()

    def index(self, key: int) -> int:
        return self._impl.index(key)

    @overload
    def index_many(self, keys: Keys, *, out: None = None) -> list[int]: ...

    @overload
    def index_many(self, keys: Keys, *, out: Out) -> Out: ...

    def index_many(
        self, keys: Keys, *, out: Buffer | None = None
    ) -> list[int] | Buffer:
        return self._impl.index_many(keys, out=out)

    @overload
    def lookup_exact_many(self, keys: Keys, *, out: None = None) -> list[int]: ...

    @overload
    def lookup_exact_many(self, keys: Keys, *, out: Out) -> Out: ...

    def lookup_exact_many(
        self, keys: Keys, *, out: Buffer | None = None
    ) -> list[int] | Buffer:
        return self._impl.lookup_exact_many(keys, out=out)

    def index_into(
        self,
        keys: Sequence[int] | Iterable[int] | Buffer,
        out: Buffer,
    ) -> int:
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
    hash_function: GoodHashFunction | str = GoodHashFunction.MultiplyShiftR,
    backend: TableBackend | str = TableBackend.Auto,
    preserve_order: bool = False,
    keys_are_sorted: bool = False,
    bipartite: bool = False,
    fast_range: bool = False,
    bank1_ratio: float | None = None,
    bank2_ratio: float | None = None,
    asymmetry_preset: str | None = None,
    cache_skew: bool | None = None,
    disable_odd_seeds: bool = False,
    prefetch: bool = False,
    deep_prefetch_batch: bool = True,
    exact: bool = True,
    vector_width: int = 16,
    key_size_bytes: Literal[4, 8] = 4,
    library_path: str | Path | None = None,
) -> Table:
    """Build a table, optionally using FastRange bank ratios or a preset.

    Use bank1_ratio and/or bank2_ratio for elements per key, or choose
    asymmetry_preset="Auto", "L1", "L2" or "L3". Any of these options
    enables FastRange and cache skew. Set cache_skew=False to disable
    skew, or cache_skew=True alone for skewed symmetric FastRange.
    """
    fast_range = fast_range or any(
        value is not None
        for value in (bank1_ratio, bank2_ratio, asymmetry_preset, cache_skew)
    )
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
    if is_pilot and preserve_order:
        raise ValueError(
            "Compact PilotMphf algorithm is non-order-preserving; "
            "set preserve_order=False."
        )
    if is_pilot and (bipartite or fast_range or disable_odd_seeds):
        raise ValueError(
            "bipartite, fast_range, and disable_odd_seeds flags only apply "
            "to the chm01 algorithm."
        )

    options = BuildTableOptions(
        algorithm=normalized_algorithm,
        hash_function=normalized_hash_function,
        backend=normalized_backend,
        preserve_order=preserve_order,
        keys_are_sorted=keys_are_sorted,
        bipartite=(bipartite or fast_range) if not is_pilot else False,
        fast_range=fast_range if not is_pilot else False,
        bank1_ratio=bank1_ratio,
        bank2_ratio=bank2_ratio,
        asymmetry_preset=asymmetry_preset,
        cache_skew=cache_skew,
        disable_odd_seeds=disable_odd_seeds if not is_pilot else False,
        prefetch=prefetch,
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
        fast_range=options.fast_range,
        bank1_ratio=options.bank1_ratio,
        bank2_ratio=options.bank2_ratio,
        asymmetry_preset=options.asymmetry_preset,
        cache_skew=options.cache_skew,
        disable_odd_seeds=options.disable_odd_seeds,
        compact_pilot=is_pilot,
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
        bipartite=options.bipartite,
        fast_range=options.fast_range,
        disable_odd_seeds=options.disable_odd_seeds,
        prefetch=options.prefetch,
    )
