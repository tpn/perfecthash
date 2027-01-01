# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import sys
from decimal import Decimal, InvalidOperation
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    StrictFloat,
    StrictInt,
    ValidationInfo,
    field_validator,
    model_validator,
)

from .hash_functions import GoodHashFunction

OfflineAlgorithm = Literal["Chm01", "Chm02"]
TuneOrder = Literal["Auto", "Sorted", "Random"]
FastRangePreset = Literal["None", "Auto", "L1", "L2", "L3"]

_UINT32_MAX = 2**32 - 1
_Count = Annotated[int, Field(strict=True, gt=0, le=_UINT32_MAX)]


def _check_native_scale(number: float) -> float:
    # Native wstrtod divides the integer mantissa by a power of ten.
    # A divisor above 1e308 overflows, even for some nonzero doubles.
    if int(Decimal(str(number)).as_tuple().exponent) < -308:
        raise ValueError("value would underflow in the native parser")
    return number


_Ratio = Annotated[
    float, Field(strict=True, gt=0, le=_UINT32_MAX), AfterValidator(_check_native_scale)
]

# BEST_COVERAGE_TYPE_TABLE in PerfectHash.h pairs Highest and Lowest
# except for the final lexicographic GPU rule. Keep the target widths
# in sync with DoesBestCoverageTypeUseDouble and ...UseULongLong.
_DOUBLE_METRICS = (
    "Slope",
    "PredictedNumberOfFilledCacheLines",
    "Rank",
    "GpuSectorRank",
    "WindowedEndpointCacheLines",
    "HardwareLocalityScore",
    "WindowedEndpointPages",
)
_UINT64_METRICS = (
    "Score",
    "GpuSectorScore",
    "EndpointReadConcentration",
    "SimulatedDtlbMisses",
)
_UINT32_METRICS = (
    "NumberOfEmptyPages",
    "NumberOfEmptyLargePages",
    "NumberOfEmptyCacheLines",
    "NumberOfEmptyGpuSectors",
    "NumberOfEmptyGpuCacheLines",
    "NumberOfUsedPages",
    "NumberOfUsedLargePages",
    "NumberOfUsedCacheLines",
    "NumberOfUsedGpuSectors",
    "NumberOfUsedGpuCacheLines",
    "MaxGraphTraversalDepth",
    "TotalGraphTraversals",
    "NumberOfEmptyVertices",
    "NumberOfCollisionsDuringAssignment",
    "MaxAssignedPerCacheLineCount",
    "MaxAssignedPerGpuSectorCount",
    "MaxAssignedPerGpuCacheLineCount",
    "MaxAssignedPerCacheLineCountForKeysSubset",
    "MaxAssignedPerGpuSectorCountForKeysSubset",
    "MaxAssignedPerGpuCacheLineCountForKeysSubset",
    "NumberOfPagesUsedByKeysSubset",
    "NumberOfLargePagesUsedByKeysSubset",
    "NumberOfCacheLinesUsedByKeysSubset",
    "NumberOfGpuSectorsUsedByKeysSubset",
    "NumberOfGpuCacheLinesUsedByKeysSubset",
    "NumberOfEndpointUsedCacheLines",
    "NumberOfEndpointEmptyCacheLines",
    "NumberOfKeysWithVerticesMappingToSameCacheLine",
)
BEST_COVERAGE_TYPE_NAMES = (
    *(
        direction + metric
        for metric in (*_UINT32_METRICS, *_UINT64_METRICS, *_DOUBLE_METRICS)
        for direction in ("Highest", "Lowest")
    ),
    "LowestGpuSectorsThenCacheLines",
)


class _CreateOptions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    output_dir: Path
    hash_function: GoodHashFunction = GoodHashFunction.XorShiftMultiplyRX
    algorithm: OfflineAlgorithm = "Chm01"
    mask_function: Literal["And"] = "And"
    maximum_concurrency: NonNegativeInt = 0
    key_size_bytes: Literal[1, 2, 4, 8] | None = None
    disable_implicit_key_downsizing: bool = False
    compile: bool = False
    binary_only: bool = False
    index_only: bool = False
    skip_test_after_create: bool = False
    json_output: Path | str | None = None
    do_not_try_use_hash16_impl: bool = False
    use_bipartite_graph: bool = False
    use_fast_range: bool = True
    disable_odd_seeds: bool = False
    graph_impl: Annotated[int, Field(ge=1, le=3)] | None = None
    max_solve_time_in_seconds: _Count | None = None

    find_best_graph: bool = False
    best_coverage_type: str | None = None
    best_coverage_attempts: _Count | None = None
    best_coverage_target_value: StrictInt | StrictFloat | str | None = None
    best_coverage_dtlb_entries: (
        Annotated[int, Field(strict=True, ge=16, le=256)] | None
    ) = None
    max_number_of_equal_best_graphs: _Count | None = None
    min_number_of_keys_for_find_best_graph: _Count | None = None
    use_key_delta_pre_filter: bool = False
    tune_best_graph: bool = False
    tune_best_graph_with_score: bool = False
    tune_best_graph_order: TuneOrder | None = None
    best_graph_shortlist_count: StrictInt | None = None
    fixed_attempts: _Count | None = None
    max_attempts: _Count | None = None
    max_solve_attempts: _Count | None = None

    table_elements: _Count | None = None
    fast_range_asymmetry_preset: FastRangePreset | None = None
    fast_range_bank1_ratio: _Ratio | None = None
    fast_range_bank2_ratio: _Ratio | None = None
    fast_range_bank1_elements: _Count | None = None
    fast_range_bank2_elements: _Count | None = None
    use_cache_skew: bool = False
    disable_cache_skew: bool = False

    @field_validator("json_output")
    @classmethod
    def validate_json_output(cls, value: Path | str | None) -> Path | str | None:
        if value is not None:
            path = str(value)
            if not path or "\r" in path or "\n" in path:
                raise ValueError("expected '-' or a nonempty path without line breaks")
        return value

    @field_validator("best_coverage_type")
    @classmethod
    def validate_coverage_type(cls, value: str | None) -> str | None:
        if value is not None and value not in BEST_COVERAGE_TYPE_NAMES:
            raise ValueError(f"unknown coverage type {value!r}")
        return value

    @field_validator("best_coverage_target_value")
    @classmethod
    def validate_target(
        cls, value: int | float | str | None, info: ValidationInfo
    ) -> int | float | str | None:
        if value is None:
            return None
        primary = info.data.get("best_coverage_type")
        if not primary:
            raise ValueError(
                "--best-coverage-target-value requires --best-coverage-type"
            )
        metric = primary.removeprefix("Highest").removeprefix("Lowest")
        # Keep integer inputs exact even above 2**53. Normalizing through a
        # float first could round a fractional target into an accepted integer.
        if isinstance(value, str) and "_" in value:
            raise ValueError("expected a numeric target")
        try:
            target = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError("expected a numeric target") from exc
        if not target.is_finite():
            raise ValueError("expected a finite target")
        if metric in _DOUBLE_METRICS:
            number = float(target)
            if not math.isfinite(number) or (target != 0 and number == 0):
                raise ValueError("target is outside the range of a double")
            # At the top of the double range, alternate spellings can
            # overflow the native parser even if Python rounds down.
            if not number or abs(number) == sys.float_info.max:
                return number
            # Native wstrtod keeps 18 digits before it scales the mantissa.
            # Truncate without rounding through float or the Decimal context.
            sign, digits, _ = target.as_tuple()
            digits = digits[:18]
            exponent = target.adjusted() + 1 - len(digits)
            if exponent < -308:
                # Preserve trailing zeros unless the divisor would overflow.
                while digits[-1] == 0:
                    digits = digits[:-1]
                    exponent += 1
                if exponent < -308:
                    raise ValueError("value would underflow in the native parser")
            if exponent == 0 and len(digits) <= sys.float_info.dig:
                return number
            literal = str(Decimal((sign, digits, exponent))).lower()
            return number if literal == str(number) else literal
        limit = 2**64 - 1 if metric in _UINT64_METRICS else _UINT32_MAX
        if not 0 <= target <= limit or target != target.to_integral_value():
            raise ValueError(f"{primary} requires an integer target in 0..{limit}")
        return int(target)

    @property
    def _requires_subset(self) -> bool:
        primary = self.best_coverage_type or ""
        return (
            primary.endswith("KeysSubset")
            or primary == "LowestGpuSectorsThenCacheLines"
        )

    @property
    def _may_stay_wide(self) -> bool:
        # Hash selection precedes loading. A 64-bit set may need more than
        # 32 separating bits, even with implicit downsizing enabled.
        return self.key_size_bytes == 8 or (
            self.key_size_bytes is None and self._text_keys
        )

    @property
    def _prefer_classic(self) -> bool:
        return (
            (self.disable_implicit_key_downsizing and self._may_stay_wide)
            or self.use_key_delta_pre_filter
            or (isinstance(self, CreateRequest) and self.use_fixed_seed1_contraction)
        )

    @property
    def _text_keys(self) -> bool:
        return (
            isinstance(self, CreateRequest)
            and self.keys_path.name.lower().endswith(".txt")
        ) or (isinstance(self, BulkCreateRequest) and self.text_keys)

    @model_validator(mode="after")
    def validate_search(self) -> Self:
        if "hash_function" not in self.model_fields_set and (
            self._may_stay_wide or self._prefer_classic
        ):
            object.__setattr__(self, "hash_function", GoodHashFunction.MultiplyShiftRX)
        if self.binary_only and self.compile:
            raise ValueError("--binary-only cannot be combined with --compile")
        tuning = self.tune_best_graph or self.tune_best_graph_with_score
        ranking = self.find_best_graph or tuning
        if self.fixed_attempts and self.max_attempts:
            raise ValueError("--fixed-attempts cannot be combined with --max-attempts")
        # Native ranking clears improvement and tie stops for fixed runs,
        # then evaluates the target value independently.
        if self.fixed_attempts and (
            self.best_coverage_attempts or self.max_number_of_equal_best_graphs
        ):
            raise ValueError(
                "--fixed-attempts overrides --best-coverage-attempts and "
                "--max-number-of-equal-best-graphs. Omit improvement and tie limits."
            )
        if self.max_solve_attempts and (
            ranking or self.fixed_attempts or self.max_attempts
        ):
            raise ValueError(
                "--max-solve-attempts cannot be combined with --fixed-attempts, "
                "--max-attempts, --find-best-graph or tuning"
            )
        if self.best_graph_shortlist_count not in (None, 3, 5):
            raise ValueError("--best-graph-shortlist-count must be 3 or 5")
        if not tuning and (
            self.tune_best_graph_order or self.best_graph_shortlist_count
        ):
            raise ValueError(
                "--tune-best-graph-order and --best-graph-shortlist-count "
                "require --tune-best-graph or --tune-best-graph-with-score"
            )
        if tuning and self.algorithm != "Chm01":
            raise ValueError("--tune-best-graph requires Chm01")
        # GraphInitializeKeyDeltas uses the original input width, even when
        # the solver can downsize keys. Text input may infer it at load time.
        if self.use_key_delta_pre_filter and (
            not ranking
            or self.algorithm != "Chm01"
            or self.key_size_bytes not in (None, 4)
            or (self._text_keys and self.key_size_bytes is None)
            or self.hash_function
            not in (GoodHashFunction.MultiplyShiftR, GoodHashFunction.MultiplyShiftRX)
            or (self.best_coverage_type or "LowestWindowedEndpointCacheLines")
            not in ("LowestWindowedEndpointCacheLines", "LowestWindowedEndpointPages")
        ):
            raise ValueError(
                "--use-key-delta-pre-filter requires Chm01 ranking on sorted "
                "32-bit inputs with MultiplyShiftR or MultiplyShiftRX and "
                "LowestWindowedEndpointCacheLines or LowestWindowedEndpointPages. "
                "Set --key-size-bytes 4 for text keys."
            )
        if self.tune_best_graph_with_score and (
            self.best_graph_shortlist_count == 5
            or self.best_coverage_type not in (None, "LowestWindowedEndpointCacheLines")
        ):
            raise ValueError(
                "--tune-best-graph-with-score requires a shortlist of 3 and "
                "the default LowestWindowedEndpointCacheLines primary"
            )
        has_subset = isinstance(self, CreateRequest) and self.keys_subset is not None
        if self._requires_subset and not has_subset:
            raise ValueError(
                f"{self.best_coverage_type} requires --keys-subset on create"
            )
        # ScoresKeysSubset also accepts optional probes for endpoint rules
        # and for timing a shortlist, regardless of its primary rule.
        if has_subset and not (tuning or self._requires_subset):
            primary = self.best_coverage_type or ""
            if "Endpoint" not in primary and not primary.endswith(
                (
                    "NumberOfKeysWithVerticesMappingToSameCacheLine",
                    "HardwareLocalityScore",
                    "SimulatedDtlbMisses",
                )
            ):
                raise ValueError(
                    "--keys-subset requires a subset or endpoint objective or tuning"
                )
        if self.key_size_bytes == 8 and self.disable_implicit_key_downsizing:
            if tuning or has_subset or self.algorithm == "Chm02":
                raise ValueError(
                    "tuning, --keys-subset and Chm02 require 32-bit solver keys"
                )
            if (
                self.binary_only
                or self.graph_impl in (1, 2)
                or self.hash_function
                not in (
                    GoodHashFunction.MultiplyShiftR,
                    GoodHashFunction.MultiplyShiftRX,
                )
            ):
                raise ValueError(
                    "native 64-bit keys require source output, graph implementation 3 "
                    "and MultiplyShiftR or MultiplyShiftRX"
                )
        if self.find_best_graph and not tuning:
            if self.best_coverage_type is None:
                raise ValueError("--find-best-graph requires --best-coverage-type")
            if not (
                self.fixed_attempts
                or self.best_coverage_attempts
                or self.best_coverage_target_value is not None
            ):
                raise ValueError(
                    "--find-best-graph requires --best-coverage-attempts, "
                    "--fixed-attempts or --best-coverage-target-value"
                )
        if not ranking and (
            self.best_coverage_type
            or self.best_coverage_attempts
            or self.best_coverage_dtlb_entries
            or self.max_number_of_equal_best_graphs
            or self.min_number_of_keys_for_find_best_graph
        ):
            raise ValueError("coverage options require --find-best-graph or tuning")
        # A target, improvement or tie may never occur. Any of them also
        # suppresses the tuner's default budget of 256 attempts.
        if (
            self.best_coverage_attempts
            or self.max_number_of_equal_best_graphs
            or self.best_coverage_target_value is not None
        ) and not (
            self.fixed_attempts or self.max_attempts or self.max_solve_time_in_seconds
        ):
            raise ValueError(
                "This search could run indefinitely. Add --max-attempts or "
                "--max-solve-time-in-seconds."
            )
        return self

    @model_validator(mode="after")
    def validate_layout(self) -> Self:
        if self.use_cache_skew and self.disable_cache_skew:
            raise ValueError("--use-cache-skew and --disable-cache-skew are exclusive")
        preset = self.fast_range_asymmetry_preset not in (None, "None")
        custom = preset
        for bank, ratio, elements in (
            (1, self.fast_range_bank1_ratio, self.fast_range_bank1_elements),
            (2, self.fast_range_bank2_ratio, self.fast_range_bank2_elements),
        ):
            if ratio and elements:
                raise ValueError(f"choose a ratio or an element count for bank {bank}")
            if ratio or elements:
                custom = True
                if preset:
                    raise ValueError(
                        "an active preset conflicts with explicit bank sizes"
                    )
        if "use_fast_range" not in self.model_fields_set:
            # Small, fixed power-of-two tables can be below the alignment
            # required for two FastRange banks. Explicit bank sizes and
            # active presets select FastRange in the native parser.
            prefer_pow2 = (
                self._prefer_classic
                or self.use_bipartite_graph
                or self.graph_impl in (1, 2)
                or self.table_elements == 16
                or (self.table_elements == 32 and not self.do_not_try_use_hash16_impl)
            )
            object.__setattr__(self, "use_fast_range", custom or not prefer_pow2)
        if custom and not self.use_fast_range:
            raise ValueError("--no-fast-range conflicts with bank sizes and presets")
        if (self.use_bipartite_graph or self.use_fast_range) and self.graph_impl in (
            1,
            2,
        ):
            raise ValueError("bipartite and FastRange layouts require --graph-impl 3")
        if isinstance(self, CreateRequest) and self.use_fixed_seed1_contraction:
            if self.max_solve_attempts == _UINT32_MAX:
                raise ValueError(
                    "--use-fixed-seed1-contraction treats 4294967295 as unlimited. "
                    "Use --max-solve-attempts with a smaller limit."
                )
            if (
                self.algorithm != "Chm02"
                or self.hash_function != GoodHashFunction.MultiplyShiftRX
                or self.use_bipartite_graph
                or self.use_fast_range
                or self.disable_odd_seeds
                or self.find_best_graph
                or self.fixed_attempts
                or self.max_attempts
            ):
                raise ValueError(
                    "--use-fixed-seed1-contraction requires classic Chm02 "
                    "MultiplyShiftRX And with odd seeds and first-winner mode. "
                    "Use --max-solve-attempts to limit the search."
                )
        if self.use_cache_skew and not self.use_fast_range:
            raise ValueError("--use-cache-skew requires FastRange")
        size = self.table_elements
        if size is not None:
            if (
                custom
                or self.fast_range_asymmetry_preset is not None
                or self.use_cache_skew
                or self.disable_cache_skew
            ):
                raise ValueError(
                    "--table-elements conflicts with bank sizes, presets and skew"
                )
            if self.use_fast_range:
                # FastRange needs fewer keys than vertices. If even the
                # largest possible input misses the ranking threshold, the
                # subset rule cannot force 32-bit assignments. Leave cases
                # that depend on the actual key count to the solver.
                tuning = self.tune_best_graph or self.tune_best_graph_with_score
                minimum = self.min_number_of_keys_for_find_best_graph or (
                    1 if tuning else 512
                )
                subset_may_rank = self._requires_subset and size > minimum
                use16 = size <= 65536 and not (
                    self.do_not_try_use_hash16_impl or subset_may_rank
                )
                alignment = 64 if use16 else 32
                if size % alignment:
                    raise ValueError(
                        f"FastRange requires a multiple of {alignment} table elements"
                    )
            elif size < 16 or size & (size - 1):
                raise ValueError(
                    "--table-elements must be a power of two of at least 16"
                )
        return self


class CreateRequest(_CreateOptions):
    keys_path: Path
    use_fixed_seed1_contraction: bool = False
    keys_subset: str | list[StrictInt] | None = None

    @field_validator("keys_subset")
    @classmethod
    def validate_subset(cls, value: str | list[int] | None) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            parts = [part.strip() for part in value.split(",")]
            if not all(part.isascii() and part.isdecimal() for part in parts):
                raise ValueError("expected comma-separated unsigned integers")
            value = [int(part) for part in parts]
        if not value or any(not 0 <= key <= _UINT32_MAX for key in value):
            raise ValueError("expected at least one unsigned 32-bit key")
        if any(left >= right for left, right in pairwise(value)):
            raise ValueError("--keys-subset requires distinct keys in ascending order")
        return ",".join(map(str, value))


class BulkCreateRequest(_CreateOptions):
    keys_dir: Path
    text_keys: bool = False
    quiet: bool = False
