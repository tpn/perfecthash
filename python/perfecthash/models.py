from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt, model_validator

from .hash_functions import GoodHashFunction


class _CreateOptions(BaseModel):
    model_config = ConfigDict(frozen=True)

    key_size_bytes: Literal[1, 2, 4, 8] | None = None
    disable_implicit_key_downsizing: bool = False
    compile: bool = False
    binary_only: bool = False
    skip_test_after_create: bool = False

    @model_validator(mode="after")
    def validate_output(self) -> Self:
        if self.binary_only and self.compile:
            raise ValueError("--binary-only cannot be combined with --compile")
        return self


class CreateRequest(_CreateOptions):
    keys_path: Path
    output_dir: Path
    hash_function: GoodHashFunction
    algorithm: Literal["Chm01"] = "Chm01"
    mask_function: Literal["And"] = "And"
    maximum_concurrency: NonNegativeInt = 0
    disable_csv_output_file: bool = False
    do_not_try_use_hash16_impl: bool = False
    use_bipartite_graph: bool = False
    use_fast_range: bool = False
    disable_odd_seeds: bool = False
    graph_impl: PositiveInt | None = None
    max_solve_time_in_seconds: PositiveInt | None = None


class BulkCreateRequest(_CreateOptions):
    keys_dir: Path
    text_keys: bool = False
    output_dir: Path
    hash_function: GoodHashFunction
    algorithm: Literal["Chm01"] = "Chm01"
    mask_function: Literal["And"] = "And"
    maximum_concurrency: NonNegativeInt = 0
    quiet: bool = False
    disable_csv_output_file: bool = False
    omit_csv_row_if_table_create_failed: bool = False
    omit_csv_row_if_table_create_succeeded: bool = False
    do_not_try_use_hash16_impl: bool = False
    use_bipartite_graph: bool = False
    use_fast_range: bool = False
    disable_odd_seeds: bool = False
    graph_impl: PositiveInt | None = None
    max_solve_time_in_seconds: PositiveInt | None = None
