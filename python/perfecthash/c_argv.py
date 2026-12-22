from __future__ import annotations

from .models import BulkCreateRequest, CreateRequest


def _key_options(request: CreateRequest | BulkCreateRequest) -> list[str]:
    flags = []
    if isinstance(request, BulkCreateRequest) and request.text_keys:
        flags.append("--TextKeys")
    if request.key_size_bytes is not None:
        flags.append(f"--KeySizeInBytes={request.key_size_bytes}")
    if request.disable_implicit_key_downsizing:
        flags.append("--DisableImplicitKeyDownsizing")
    return flags


def render_create_c_argv(request: CreateRequest) -> list[str]:
    argv = [
        "PerfectHashCreate",
        str(request.keys_path),
        str(request.output_dir),
        request.algorithm,
        request.hash_function.value,
        request.mask_function,
        str(request.maximum_concurrency),
        *_key_options(request),
    ]

    if request.compile:
        argv.append("--Compile")

    if request.binary_only:
        argv.append("--BinaryOnly")

    if request.skip_test_after_create:
        argv.append("--SkipTestAfterCreate")

    if request.disable_csv_output_file:
        argv.append("--DisableCsvOutputFile")

    if request.do_not_try_use_hash16_impl:
        argv.append("--DoNotTryUseHash16Impl")

    if request.use_fast_range:
        argv.append("--UseFastRange")
    elif request.use_bipartite_graph:
        argv.append("--UseBipartiteGraph")

    if request.disable_odd_seeds:
        argv.append("--DisableOddSeeds")

    if request.graph_impl is not None:
        argv.append(f"--GraphImpl={request.graph_impl}")

    if request.max_solve_time_in_seconds is not None:
        argv.append(f"--MaxSolveTimeInSeconds={request.max_solve_time_in_seconds}")

    return argv


def render_bulk_create_c_argv(request: BulkCreateRequest) -> list[str]:
    argv = [
        "PerfectHashBulkCreate",
        str(request.keys_dir),
        str(request.output_dir),
        request.algorithm,
        request.hash_function.value,
        request.mask_function,
        str(request.maximum_concurrency),
        *_key_options(request),
    ]

    if request.compile:
        argv.append("--Compile")

    if request.binary_only:
        argv.append("--BinaryOnly")

    if request.skip_test_after_create:
        argv.append("--SkipTestAfterCreate")

    if request.quiet:
        argv.append("--Quiet")

    if request.disable_csv_output_file:
        argv.append("--DisableCsvOutputFile")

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

    if request.disable_odd_seeds:
        argv.append("--DisableOddSeeds")

    if request.graph_impl is not None:
        argv.append(f"--GraphImpl={request.graph_impl}")

    if request.max_solve_time_in_seconds is not None:
        argv.append(f"--MaxSolveTimeInSeconds={request.max_solve_time_in_seconds}")

    return argv
