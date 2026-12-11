from __future__ import annotations

from collections.abc import Buffer, Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

from .hash_functions import GoodHashFunction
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

    hash_function: GoodHashFunction = GoodHashFunction.MultiplyShiftR
    backend: TableBackend = TableBackend.Auto
    preserve_order: bool = False
    keys_are_sorted: bool = False
    bipartite: bool = False
    fast_range: bool = False
    vector_width: int = 16
    key_size_bytes: Literal[4, 8] = 4
    library_path: Path | None = None


class _TableImpl(Protocol):
    @property
    def hash_function(self) -> GoodHashFunction: ...

    @property
    def key_count(self) -> int: ...

    @property
    def library_path(self) -> Path: ...

    @property
    def preserve_order(self) -> bool: ...

    @property
    def effective_vector_width(self) -> int: ...

    def close(self) -> None: ...

    def index(self, key: int) -> int: ...

    def index_into(
        self,
        keys: Sequence[int] | Iterable[int] | Buffer,
        out: Buffer,
    ) -> int: ...

    def indexes(self, keys: Sequence[int] | Iterable[int] | Buffer) -> list[int]: ...


class Table:
    def __init__(
        self,
        impl: _TableImpl,
        *,
        backend: TableBackend,
        bipartite: bool = False,
        fast_range: bool = False,
    ) -> None:
        self._impl = impl
        self.backend = backend
        self.hash_function = impl.hash_function
        self.library_path = impl.library_path
        self.preserve_order = impl.preserve_order
        self.bipartite = bipartite or fast_range
        self.fast_range = fast_range
        self.vector_width = impl.effective_vector_width

    @property
    def key_count(self) -> int:
        return self._impl.key_count

    def close(self) -> None:
        self._impl.close()

    def index(self, key: int) -> int:
        return self._impl.index(key)

    def index_many(
        self,
        keys: Sequence[int] | Iterable[int] | Buffer,
    ) -> list[int]:
        return self._impl.indexes(keys)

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
    hash_function: GoodHashFunction | str = GoodHashFunction.MultiplyShiftR,
    backend: TableBackend | str = TableBackend.Auto,
    preserve_order: bool = False,
    keys_are_sorted: bool = False,
    bipartite: bool = False,
    fast_range: bool = False,
    vector_width: int = 16,
    key_size_bytes: Literal[4, 8] = 4,
    library_path: str | Path | None = None,
) -> Table:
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

    options = BuildTableOptions(
        hash_function=normalized_hash_function,
        backend=normalized_backend,
        preserve_order=preserve_order,
        keys_are_sorted=keys_are_sorted,
        bipartite=bipartite or fast_range,
        fast_range=fast_range,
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
        key_size_bytes=options.key_size_bytes,
        library_path=options.library_path,
    )
    resolved_backend = _NATIVE_TO_BACKEND.get(
        impl.effective_backend_id,
        TableBackend.RawdogJit
        if options.backend == TableBackend.Auto
        else options.backend,
    )
    return Table(
        impl,
        backend=resolved_backend,
        bipartite=options.bipartite,
        fast_range=options.fast_range,
    )
