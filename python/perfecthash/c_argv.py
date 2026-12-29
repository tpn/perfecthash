# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from .models import BulkCreateRequest, CreateRequest


def _render(
    request: CreateRequest | BulkCreateRequest, program: str, source: Path
) -> list[str]:
    argv = [
        program,
        str(source),
        str(request.output_dir),
        request.algorithm,
        request.hash_function.value,
        request.mask_function,
        str(request.maximum_concurrency),
    ]

    if request.algorithm == "Chm02":
        argv.extend(["--CuConcurrency=1", "--CuDevices=0"])
    if isinstance(request, BulkCreateRequest) and request.text_keys:
        argv.append("--TextKeys")
    if request.key_size_bytes is not None:
        argv.append(f"--KeySizeInBytes={request.key_size_bytes}")
    if request.disable_implicit_key_downsizing:
        argv.append("--DisableImplicitKeyDownsizing")
    if request.compile:
        argv.append("--Compile")
    if request.binary_only:
        argv.append("--BinaryOnly")
    if request.index_only:
        argv.append("--IndexOnly")
    if request.skip_test_after_create:
        argv.append("--SkipTestAfterCreate")
    if isinstance(request, BulkCreateRequest) and request.quiet:
        argv.append("--Quiet")
    if request.disable_csv_output_file:
        argv.append("--DisableCsvOutputFile")
    if isinstance(request, BulkCreateRequest):
        if request.omit_csv_row_if_table_create_failed:
            argv.append("--OmitCsvRowIfTableCreateFailed")
        if request.omit_csv_row_if_table_create_succeeded:
            argv.append("--OmitCsvRowIfTableCreateSucceeded")
    if request.do_not_try_use_hash16_impl:
        argv.append("--DoNotTryUseHash16Impl")
    if request.use_fast_range:
        argv.append("--UseFastRange")
    elif request.use_bipartite_graph:
        argv.append("--UseBipartiteGraph")
    if isinstance(request, CreateRequest) and request.use_fixed_seed1_contraction:
        argv.append("--UseFixedSeed1Contraction")
    if request.disable_odd_seeds:
        argv.append("--DisableOddSeeds")
    if request.use_cache_skew:
        argv.append("--UseCacheSkew")
    if request.disable_cache_skew:
        argv.append("--DisableCacheSkew")
    if request.find_best_graph:
        argv.append("--FindBestGraph")
    if request.tune_best_graph:
        argv.append("--TuneBestGraph")
    if request.tune_best_graph_with_score:
        argv.append("--TuneBestGraphWithScore")
    if request.use_key_delta_pre_filter:
        argv.append("--UseKeyDeltaPreFilter")
    if isinstance(request, CreateRequest) and request.keys_subset:
        argv.append(f"--KeysSubset={request.keys_subset}")

    # The native parser needs the primary before it can decode the target.
    for name, value in (
        ("GraphImpl", request.graph_impl),
        ("MaxSolveTimeInSeconds", request.max_solve_time_in_seconds),
        ("BestCoverageType", request.best_coverage_type),
        ("BestCoverageAttempts", request.best_coverage_attempts),
        ("BestCoverageTargetValue", request.best_coverage_target_value),
        ("BestCoverageDtlbEntries", request.best_coverage_dtlb_entries),
        ("MaxNumberOfEqualBestGraphs", request.max_number_of_equal_best_graphs),
        (
            "MinNumberOfKeysForFindBestGraph",
            request.min_number_of_keys_for_find_best_graph,
        ),
        ("TuneBestGraphOrder", request.tune_best_graph_order),
        ("BestGraphShortlistCount", request.best_graph_shortlist_count),
        ("FixedAttempts", request.fixed_attempts),
        ("MaxAttempts", request.max_attempts),
        ("MaxSolveAttempts", request.max_solve_attempts),
        ("TableElements", request.table_elements),
        ("FastRangeAsymmetryPreset", request.fast_range_asymmetry_preset),
        ("FastRangeBank1Ratio", request.fast_range_bank1_ratio),
        ("FastRangeBank2Ratio", request.fast_range_bank2_ratio),
        ("FastRangeBank1Elements", request.fast_range_bank1_elements),
        ("FastRangeBank2Elements", request.fast_range_bank2_elements),
    ):
        # Native wstrtod counts leading zeros against its 18-digit mantissa.
        # Use scientific notation when fixed notation would lose digits.
        if isinstance(value, float) or (
            name == "BestCoverageTargetValue" and isinstance(value, str)
        ):
            literal = str(value)
            mantissa = literal.partition("e")[0].lstrip("-").replace(".", "")
            if len(mantissa) > 18:
                value = f"{Decimal(literal):e}"
        if value is not None:
            argv.append(f"--{name}={value}")
    return argv


def render_create_c_argv(request: CreateRequest) -> list[str]:
    return _render(request, "PerfectHashCreate", request.keys_path)


def render_bulk_create_c_argv(request: BulkCreateRequest) -> list[str]:
    return _render(request, "PerfectHashBulkCreate", request.keys_dir)
