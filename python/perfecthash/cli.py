# Copyright (c) 2018 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import os
import shlex
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal, TypedDict, cast

import typer
from pydantic import ValidationError

from ._version import __version__
from .advisor import (
    advise_configuration,
    format_recommendation_markdown,
    load_advisor_catalog,
)
from .c_argv import render_bulk_create_c_argv, render_create_c_argv
from .c_cli import (
    format_command,
    render_bulk_create_command,
    render_create_command,
    run_bulk_create_command,
    run_create_command,
)
from .discovery import source_checkout_root
from .hash_functions import GOOD_HASH_FUNCTION_NAMES, GoodHashFunction
from .models import (
    BulkCreateRequest,
    CreateRequest,
    FastRangePreset,
    OfflineAlgorithm,
    TuneOrder,
)
from .table import TableAlgorithm, build_table, normalize_table_algorithm
from .wasm import (
    WasmAlgorithmMode,
    WasmBundleMetadata,
    WasmLayoutMode,
    emit_esm_loader_snippet,
    format_wasm_bundle_markdown,
    inspect_wasm_bundle,
    pack_wasm_bundle,
)

app = typer.Typer(
    add_completion=True,
    help="PerfectHash Python CLI.",
    no_args_is_help=True,
)
wasm_app = typer.Typer(
    help="Pack and inspect portable WebAssembly (.phwasm) table bundles.",
    no_args_is_help=True,
)
app.add_typer(wasm_app, name="wasm")

_dev_cli = (
    source_checkout_root(__file__) is not None
    or os.environ.get("PERFECTHASH_DEV_CLI") == "1"
)
for _name, _module in (
    ("dev", "perfecthash.dev.cli"),
    ("docs", "perfecthash.docs.cli"),
    ("scope", "perfecthash.scope.cli"),
    ("bolt", "perfecthash.bolt.cli"),
):
    if _name in {"dev", "docs"} and not _dev_cli:
        continue
    try:
        _commands = importlib.import_module(_module)
    except ModuleNotFoundError as _error:
        if _error.name not in {_module, _module.rpartition(".")[0]}:
            raise
    else:
        app.add_typer(_commands.app, name=_name)


def _version_callback(value: bool) -> None:
    if not value:
        return

    typer.echo(f"ph {__version__}")
    raise typer.Exit()


@app.callback()
def callback(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            callback=_version_callback,
            help="Show the package version and exit.",
            is_eager=True,
        ),
    ] = None,
) -> None:
    del version


OfflineHash = Annotated[
    GoodHashFunction | None,
    typer.Option(
        "--hash-function",
        metavar="NAME",
        help="Defaults to XorShiftMultiplyRX, or MultiplyShiftRX for 64-bit "
        "inputs, auto-width text, key deltas and contraction. "
        f"Supported values: {', '.join(GOOD_HASH_FUNCTION_NAMES)}.",
    ),
]
FastRange = Annotated[
    bool,
    typer.Option("--fast-range", help="Force FastRange sizing (default for CHM)."),
]
NoFastRange = Annotated[
    bool,
    typer.Option(
        "--no-fast-range",
        "--disable-fast-range",
        help="Use power-of-two sizing for CHM.",
    ),
]


def _fast_range_override(enabled: bool, disabled: bool) -> bool | None:
    if enabled and disabled:
        raise typer.BadParameter("--fast-range conflicts with --no-fast-range")
    return enabled if enabled or disabled else None


class _OfflineOverrides(TypedDict, total=False):
    hash_function: GoodHashFunction
    use_fast_range: bool


def _offline_overrides(
    hash_function: GoodHashFunction | None, fast_range: bool, no_fast_range: bool
) -> _OfflineOverrides:
    overrides: _OfflineOverrides = {}
    if hash_function is not None:
        overrides["hash_function"] = hash_function
    layout = _fast_range_override(fast_range, no_fast_range)
    if layout is not None:
        overrides["use_fast_range"] = layout
    return overrides


OfflineKeySize = Annotated[
    int | None,
    typer.Option(
        "--key-size-bytes",
        help="Input width (1, 2, 4 or 8). Defaults to 4 for binary, auto for text.",
    ),
]
DisableKeyDownsizing = Annotated[
    bool,
    typer.Option(
        "--disable-implicit-key-downsizing",
        help="Keep native 64-bit keys for MultiplyShiftR or MultiplyShiftRX.",
    ),
]

OfflineSolver = Annotated[
    OfflineAlgorithm,
    typer.Option("--algorithm", help="Chm02 uses one CUDA worker on device 0."),
]
IndexOnly = Annotated[
    bool,
    typer.Option(
        "--index-only", help="Generate only the index, without a values array."
    ),
]
FindBestGraph = Annotated[
    bool,
    typer.Option(
        "--find-best-graph", help="Rank solutions by the selected coverage type."
    ),
]
BestCoverageType = Annotated[
    str | None,
    typer.Option(
        "--best-coverage-type",
        help="Native ranking rule, e.g. HighestEndpointReadConcentration.",
    ),
]
CoverageAttempts = Annotated[
    int | None,
    typer.Option(
        "--best-coverage-attempts",
        help=(
            "Stop after this many improvements. Also set --max-attempts "
            "or --max-solve-time-in-seconds."
        ),
    ),
]
CoverageTarget = Annotated[
    str | None,
    typer.Option(
        "--best-coverage-target-value",
        help=(
            "Stop at this numeric target. It overrides --best-coverage-attempts. "
            "Also set --max-attempts, --fixed-attempts or --max-solve-time-in-seconds."
        ),
    ),
]
DtlbEntries = Annotated[
    int | None,
    typer.Option(
        "--best-coverage-dtlb-entries",
        help="Simulated data TLB capacity from 16 to 256.",
    ),
]
MaxTies = Annotated[
    int | None,
    typer.Option(
        "--max-number-of-equal-best-graphs",
        help=(
            "Stop after this many ties for the best graph. Also set "
            "--max-attempts or --max-solve-time-in-seconds."
        ),
    ),
]
MinimumRankedKeys = Annotated[
    int | None,
    typer.Option(
        "--min-number-of-keys-for-find-best-graph",
        help="Below this key count use the first solution.",
    ),
]
UseKeyDeltaPreFilter = Annotated[
    bool,
    typer.Option(
        "--use-key-delta-pre-filter",
        help=(
            "Screen windowed Chm01 MultiplyShiftR/RX searches using sorted "
            "32-bit key deltas. This can skip good candidates."
        ),
    ),
]
TuneBestGraph = Annotated[
    bool,
    typer.Option(
        "--tune-best-graph",
        help="Time a shortlist on this CPU (Chm01, 32-bit solver keys).",
    ),
]
TuneBestGraphWithScore = Annotated[
    bool,
    typer.Option(
        "--tune-best-graph-with-score",
        help="Tune three finalists including HighestScore and the windowed primary.",
    ),
]
TuneBestGraphOrder = Annotated[
    TuneOrder | None,
    typer.Option("--tune-best-graph-order", help="Probe order for target CPU timing."),
]
BestGraphShortlistCount = Annotated[
    int | None,
    typer.Option(
        "--best-graph-shortlist-count", help="Number of tuning rules (3 or 5)."
    ),
]
FixedAttempts = Annotated[
    int | None,
    typer.Option("--fixed-attempts", help="Run a fixed number of attempts."),
]
MaxAttempts = Annotated[
    int | None,
    typer.Option("--max-attempts", help="Cap the total number of attempts."),
]
MaxSolveAttempts = Annotated[
    int | None,
    typer.Option("--max-solve-attempts", help="Cap first-winner attempts."),
]
TableElements = Annotated[
    int | None,
    typer.Option("--table-elements", help="Set a fixed vertex count."),
]
AsymmetryPreset = Annotated[
    FastRangePreset | None,
    typer.Option(
        "--fast-range-asymmetry-preset", help="Size the FastRange banks using a preset."
    ),
]
FastRangeBank1Ratio = Annotated[
    float | None,
    typer.Option("--fast-range-bank1-ratio", help="First bank elements per key."),
]
FastRangeBank2Ratio = Annotated[
    float | None,
    typer.Option("--fast-range-bank2-ratio", help="Second bank elements per key."),
]
FastRangeBank1Elements = Annotated[
    int | None,
    typer.Option(
        "--fast-range-bank1-elements", help="First bank element count before alignment."
    ),
]
FastRangeBank2Elements = Annotated[
    int | None,
    typer.Option(
        "--fast-range-bank2-elements",
        help="Second bank element count before alignment.",
    ),
]
UseCacheSkew = Annotated[
    bool,
    typer.Option(
        "--use-cache-skew", help="Skew the FastRange bank boundary by 33 cache lines."
    ),
]
DisableCacheSkew = Annotated[
    bool,
    typer.Option(
        "--disable-cache-skew", help="Disable automatic FastRange cache skew."
    ),
]


@contextmanager
def _offline_errors() -> Iterator[None]:
    """Report request validation failures as CLI usage errors."""
    try:
        yield
    except ValidationError as exc:
        error = exc.errors()[0]
        hint = None
        if error["loc"]:
            hint = "--" + str(error["loc"][0]).replace("_", "-")
        message = error["msg"].removeprefix("Value error, ")
        raise typer.BadParameter(message, param_hint=hint) from exc


def _offline_key_size(size: int | None) -> Literal[1, 2, 4, 8] | None:
    if size not in (None, 1, 2, 4, 8):
        raise typer.BadParameter("--key-size-bytes must be 1, 2, 4 or 8")
    return cast(Literal[1, 2, 4, 8] | None, size)


@app.command()
def create(
    keys_path: Annotated[
        Path,
        typer.Argument(help="Path to a binary .keys file or a text .txt file."),
    ],
    output_dir: Annotated[
        Path,
        typer.Argument(help="Directory for generated outputs."),
    ],
    hash_function: OfflineHash = None,
    maximum_concurrency: Annotated[
        int,
        typer.Option(
            "--maximum-concurrency",
            min=0,
            help="Maps to the C CLI MaximumConcurrency positional argument.",
        ),
    ] = 0,
    key_size_bytes: OfflineKeySize = None,
    disable_implicit_key_downsizing: DisableKeyDownsizing = False,
    compile_: Annotated[
        bool,
        typer.Option(
            "--compile",
            help="Emit the C CLI --Compile flag.",
        ),
    ] = False,
    binary_only: Annotated[
        bool,
        typer.Option(
            "--binary-only",
            help="Emit --BinaryOnly to skip generated source and build files.",
        ),
    ] = False,
    skip_test_after_create: Annotated[
        bool,
        typer.Option(
            "--skip-test-after-create",
            help="Emit the C CLI --SkipTestAfterCreate flag.",
        ),
    ] = False,
    disable_csv_output_file: Annotated[
        bool,
        typer.Option(
            "--disable-csv-output-file",
            help="Emit the C CLI --DisableCsvOutputFile flag.",
        ),
    ] = False,
    do_not_try_use_hash16_impl: Annotated[
        bool,
        typer.Option(
            "--do-not-try-use-hash16-impl",
            help="Emit the C CLI --DoNotTryUseHash16Impl flag.",
        ),
    ] = False,
    bipartite: Annotated[
        bool,
        typer.Option(
            "--bipartite",
            help="Emit the C CLI --UseBipartiteGraph flag.",
        ),
    ] = False,
    fast_range: FastRange = False,
    no_fast_range: NoFastRange = False,
    use_fixed_seed1_contraction: Annotated[
        bool,
        typer.Option(
            "--use-fixed-seed1-contraction",
            help=(
                "Emit --UseFixedSeed1Contraction for classic Chm02 MultiplyShiftRX "
                "with nonzero 32-bit solver keys and first-winner search."
            ),
        ),
    ] = False,
    disable_odd_seeds: Annotated[
        bool,
        typer.Option(
            "--disable-odd-seeds",
            help="Emit the C CLI --DisableOddSeeds flag.",
        ),
    ] = False,
    graph_impl: Annotated[
        int | None,
        typer.Option(
            "--graph-impl",
            min=1,
            help="Emit the C CLI --GraphImpl=<N> parameter.",
        ),
    ] = None,
    max_solve_time_in_seconds: Annotated[
        int | None,
        typer.Option(
            "--max-solve-time-in-seconds",
            min=1,
            help="Emit the C CLI --MaxSolveTimeInSeconds=<N> parameter.",
        ),
    ] = None,
    algorithm: OfflineSolver = "Chm01",
    index_only: IndexOnly = False,
    find_best_graph: FindBestGraph = False,
    best_coverage_type: BestCoverageType = None,
    best_coverage_attempts: CoverageAttempts = None,
    best_coverage_target_value: CoverageTarget = None,
    best_coverage_dtlb_entries: DtlbEntries = None,
    max_number_of_equal_best_graphs: MaxTies = None,
    min_number_of_keys_for_find_best_graph: MinimumRankedKeys = None,
    use_key_delta_pre_filter: UseKeyDeltaPreFilter = False,
    tune_best_graph: TuneBestGraph = False,
    tune_best_graph_with_score: TuneBestGraphWithScore = False,
    tune_best_graph_order: TuneBestGraphOrder = None,
    best_graph_shortlist_count: BestGraphShortlistCount = None,
    fixed_attempts: FixedAttempts = None,
    max_attempts: MaxAttempts = None,
    max_solve_attempts: MaxSolveAttempts = None,
    table_elements: TableElements = None,
    fast_range_asymmetry_preset: AsymmetryPreset = None,
    fast_range_bank1_ratio: FastRangeBank1Ratio = None,
    fast_range_bank2_ratio: FastRangeBank2Ratio = None,
    fast_range_bank1_elements: FastRangeBank1Elements = None,
    fast_range_bank2_elements: FastRangeBank2Elements = None,
    use_cache_skew: UseCacheSkew = False,
    disable_cache_skew: DisableCacheSkew = False,
    keys_subset: Annotated[
        str | None,
        typer.Option(
            "--keys-subset",
            help="Comma-separated distinct 32-bit probes in ascending order.",
        ),
    ] = None,
    emit_c_argv: Annotated[
        bool,
        typer.Option(
            "--emit-c-argv",
            help="Print the current C CLI translation and exit.",
        ),
    ] = False,
    create_binary: Annotated[
        Path | None,
        typer.Option(
            "--create-binary",
            help="Path to the offline PerfectHash create binary.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Print the resolved executable command and exit.",
        ),
    ] = False,
) -> None:
    """Generate an offline table via the existing C create workflow."""
    with _offline_errors():
        request = CreateRequest(
            keys_path=keys_path,
            output_dir=output_dir,
            maximum_concurrency=maximum_concurrency,
            key_size_bytes=_offline_key_size(key_size_bytes),
            disable_implicit_key_downsizing=disable_implicit_key_downsizing,
            compile=compile_,
            binary_only=binary_only,
            skip_test_after_create=skip_test_after_create,
            disable_csv_output_file=disable_csv_output_file,
            do_not_try_use_hash16_impl=do_not_try_use_hash16_impl,
            use_bipartite_graph=bipartite,
            **_offline_overrides(hash_function, fast_range, no_fast_range),
            use_fixed_seed1_contraction=use_fixed_seed1_contraction,
            disable_odd_seeds=disable_odd_seeds,
            graph_impl=graph_impl,
            max_solve_time_in_seconds=max_solve_time_in_seconds,
            algorithm=algorithm,
            index_only=index_only,
            find_best_graph=find_best_graph,
            best_coverage_type=best_coverage_type,
            best_coverage_attempts=best_coverage_attempts,
            best_coverage_target_value=best_coverage_target_value,
            best_coverage_dtlb_entries=best_coverage_dtlb_entries,
            max_number_of_equal_best_graphs=max_number_of_equal_best_graphs,
            min_number_of_keys_for_find_best_graph=min_number_of_keys_for_find_best_graph,
            use_key_delta_pre_filter=use_key_delta_pre_filter,
            tune_best_graph=tune_best_graph,
            tune_best_graph_with_score=tune_best_graph_with_score,
            tune_best_graph_order=tune_best_graph_order,
            best_graph_shortlist_count=best_graph_shortlist_count,
            fixed_attempts=fixed_attempts,
            max_attempts=max_attempts,
            max_solve_attempts=max_solve_attempts,
            table_elements=table_elements,
            fast_range_asymmetry_preset=fast_range_asymmetry_preset,
            fast_range_bank1_ratio=fast_range_bank1_ratio,
            fast_range_bank2_ratio=fast_range_bank2_ratio,
            fast_range_bank1_elements=fast_range_bank1_elements,
            fast_range_bank2_elements=fast_range_bank2_elements,
            use_cache_skew=use_cache_skew,
            disable_cache_skew=disable_cache_skew,
            keys_subset=keys_subset,
        )

    if emit_c_argv:
        typer.echo(
            " ".join(shlex.quote(part) for part in render_create_c_argv(request))
        )
        raise typer.Exit()

    if dry_run:
        typer.echo(
            format_command(
                render_create_command(
                    request,
                    create_binary=create_binary,
                )
            )
        )
        raise typer.Exit()

    result = run_create_command(
        request,
        create_binary=create_binary,
    )
    raise typer.Exit(code=result.returncode)


@app.command("bulk-create")
def bulk_create(
    keys_dir: Annotated[
        Path,
        typer.Argument(help="Directory of .keys files (.txt with --text-keys)."),
    ],
    output_dir: Annotated[
        Path,
        typer.Argument(help="Directory for generated outputs."),
    ],
    hash_function: OfflineHash = None,
    maximum_concurrency: Annotated[
        int,
        typer.Option(
            "--maximum-concurrency",
            min=0,
            help="Maps to the C CLI MaximumConcurrency positional argument.",
        ),
    ] = 0,
    text_keys: Annotated[
        bool,
        typer.Option("--text-keys", help="Scan only .txt files."),
    ] = False,
    key_size_bytes: OfflineKeySize = None,
    disable_implicit_key_downsizing: DisableKeyDownsizing = False,
    compile_: Annotated[
        bool,
        typer.Option(
            "--compile",
            help="Emit the C CLI --Compile flag.",
        ),
    ] = False,
    binary_only: Annotated[
        bool,
        typer.Option(
            "--binary-only",
            help="Emit --BinaryOnly to skip generated source and build files.",
        ),
    ] = False,
    skip_test_after_create: Annotated[
        bool,
        typer.Option(
            "--skip-test-after-create",
            help="Emit the C CLI --SkipTestAfterCreate flag.",
        ),
    ] = False,
    quiet: Annotated[
        bool,
        typer.Option(
            "--quiet",
            help="Emit the C CLI --Quiet flag.",
        ),
    ] = False,
    disable_csv_output_file: Annotated[
        bool,
        typer.Option(
            "--disable-csv-output-file",
            help="Emit the C CLI --DisableCsvOutputFile flag.",
        ),
    ] = False,
    omit_csv_row_if_table_create_failed: Annotated[
        bool,
        typer.Option(
            "--omit-csv-row-if-table-create-failed",
            help="Emit the C CLI --OmitCsvRowIfTableCreateFailed flag.",
        ),
    ] = False,
    omit_csv_row_if_table_create_succeeded: Annotated[
        bool,
        typer.Option(
            "--omit-csv-row-if-table-create-succeeded",
            help="Emit the C CLI --OmitCsvRowIfTableCreateSucceeded flag.",
        ),
    ] = False,
    do_not_try_use_hash16_impl: Annotated[
        bool,
        typer.Option(
            "--do-not-try-use-hash16-impl",
            help="Emit the C CLI --DoNotTryUseHash16Impl flag.",
        ),
    ] = False,
    bipartite: Annotated[
        bool,
        typer.Option(
            "--bipartite",
            help="Emit the C CLI --UseBipartiteGraph flag.",
        ),
    ] = False,
    fast_range: FastRange = False,
    no_fast_range: NoFastRange = False,
    disable_odd_seeds: Annotated[
        bool,
        typer.Option(
            "--disable-odd-seeds",
            help="Emit the C CLI --DisableOddSeeds flag.",
        ),
    ] = False,
    graph_impl: Annotated[
        int | None,
        typer.Option(
            "--graph-impl",
            min=1,
            help="Emit the C CLI --GraphImpl=<N> parameter.",
        ),
    ] = None,
    max_solve_time_in_seconds: Annotated[
        int | None,
        typer.Option(
            "--max-solve-time-in-seconds",
            min=1,
            help="Emit the C CLI --MaxSolveTimeInSeconds=<N> parameter.",
        ),
    ] = None,
    algorithm: OfflineSolver = "Chm01",
    index_only: IndexOnly = False,
    find_best_graph: FindBestGraph = False,
    best_coverage_type: BestCoverageType = None,
    best_coverage_attempts: CoverageAttempts = None,
    best_coverage_target_value: CoverageTarget = None,
    best_coverage_dtlb_entries: DtlbEntries = None,
    max_number_of_equal_best_graphs: MaxTies = None,
    min_number_of_keys_for_find_best_graph: MinimumRankedKeys = None,
    use_key_delta_pre_filter: UseKeyDeltaPreFilter = False,
    tune_best_graph: TuneBestGraph = False,
    tune_best_graph_with_score: TuneBestGraphWithScore = False,
    tune_best_graph_order: TuneBestGraphOrder = None,
    best_graph_shortlist_count: BestGraphShortlistCount = None,
    fixed_attempts: FixedAttempts = None,
    max_attempts: MaxAttempts = None,
    max_solve_attempts: MaxSolveAttempts = None,
    table_elements: TableElements = None,
    fast_range_asymmetry_preset: AsymmetryPreset = None,
    fast_range_bank1_ratio: FastRangeBank1Ratio = None,
    fast_range_bank2_ratio: FastRangeBank2Ratio = None,
    fast_range_bank1_elements: FastRangeBank1Elements = None,
    fast_range_bank2_elements: FastRangeBank2Elements = None,
    use_cache_skew: UseCacheSkew = False,
    disable_cache_skew: DisableCacheSkew = False,
    emit_c_argv: Annotated[
        bool,
        typer.Option(
            "--emit-c-argv",
            help="Print the current C CLI translation and exit.",
        ),
    ] = False,
    bulk_create_binary: Annotated[
        Path | None,
        typer.Option(
            "--bulk-create-binary",
            help="Path to the offline PerfectHash bulk-create binary.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Print the resolved executable command and exit.",
        ),
    ] = False,
) -> None:
    """Generate offline tables for a directory of keys via C bulk-create."""
    with _offline_errors():
        request = BulkCreateRequest(
            keys_dir=keys_dir,
            text_keys=text_keys,
            output_dir=output_dir,
            maximum_concurrency=maximum_concurrency,
            key_size_bytes=_offline_key_size(key_size_bytes),
            disable_implicit_key_downsizing=disable_implicit_key_downsizing,
            compile=compile_,
            binary_only=binary_only,
            skip_test_after_create=skip_test_after_create,
            quiet=quiet,
            disable_csv_output_file=disable_csv_output_file,
            omit_csv_row_if_table_create_failed=omit_csv_row_if_table_create_failed,
            omit_csv_row_if_table_create_succeeded=omit_csv_row_if_table_create_succeeded,
            do_not_try_use_hash16_impl=do_not_try_use_hash16_impl,
            use_bipartite_graph=bipartite,
            **_offline_overrides(hash_function, fast_range, no_fast_range),
            disable_odd_seeds=disable_odd_seeds,
            graph_impl=graph_impl,
            max_solve_time_in_seconds=max_solve_time_in_seconds,
            algorithm=algorithm,
            index_only=index_only,
            find_best_graph=find_best_graph,
            best_coverage_type=best_coverage_type,
            best_coverage_attempts=best_coverage_attempts,
            best_coverage_target_value=best_coverage_target_value,
            best_coverage_dtlb_entries=best_coverage_dtlb_entries,
            max_number_of_equal_best_graphs=max_number_of_equal_best_graphs,
            min_number_of_keys_for_find_best_graph=min_number_of_keys_for_find_best_graph,
            use_key_delta_pre_filter=use_key_delta_pre_filter,
            tune_best_graph=tune_best_graph,
            tune_best_graph_with_score=tune_best_graph_with_score,
            tune_best_graph_order=tune_best_graph_order,
            best_graph_shortlist_count=best_graph_shortlist_count,
            fixed_attempts=fixed_attempts,
            max_attempts=max_attempts,
            max_solve_attempts=max_solve_attempts,
            table_elements=table_elements,
            fast_range_asymmetry_preset=fast_range_asymmetry_preset,
            fast_range_bank1_ratio=fast_range_bank1_ratio,
            fast_range_bank2_ratio=fast_range_bank2_ratio,
            fast_range_bank1_elements=fast_range_bank1_elements,
            fast_range_bank2_elements=fast_range_bank2_elements,
            use_cache_skew=use_cache_skew,
            disable_cache_skew=disable_cache_skew,
        )

    if emit_c_argv:
        typer.echo(
            " ".join(shlex.quote(part) for part in render_bulk_create_c_argv(request))
        )
        raise typer.Exit()

    if dry_run:
        typer.echo(
            format_command(
                render_bulk_create_command(
                    request,
                    bulk_create_binary=bulk_create_binary,
                )
            )
        )
        raise typer.Exit()

    result = run_bulk_create_command(
        request,
        bulk_create_binary=bulk_create_binary,
    )
    raise typer.Exit(code=result.returncode)


@app.command("build-online")
def build_online(
    keys_path: Annotated[
        Path,
        typer.Argument(help="Path to the input .keys binary file."),
    ],
    algorithm: Annotated[
        TableAlgorithm | None,
        typer.Option(
            "--algorithm",
            parser=normalize_table_algorithm,
            metavar="chm01|pilot_mphf",
            help="chm01 or pilot_mphf (CompactPilot, the default without CHM options).",
        ),
    ] = None,
    hash_function: Annotated[
        GoodHashFunction | None,
        typer.Option(
            "--hash-function",
            case_sensitive=True,
            help=(
                "CHM hash function (default XorShiftMultiplyRX). "
                "Selects chm01 when --algorithm is omitted."
            ),
        ),
    ] = None,
    key_size_bytes: Annotated[
        int,
        typer.Option(
            "--key-size-bytes",
            help="Key width in bytes inside the .keys file (4 or 8).",
        ),
    ] = 4,
    bipartite: Annotated[
        bool,
        typer.Option("--bipartite", help="Enable bipartite 2-graph CHM."),
    ] = False,
    fast_range: FastRange = False,
    no_fast_range: NoFastRange = False,
    bank1_ratio: Annotated[
        float | None,
        typer.Option("--bank1-ratio", help="FastRange bank 1 elements per key."),
    ] = None,
    bank2_ratio: Annotated[
        float | None,
        typer.Option("--bank2-ratio", help="FastRange bank 2 elements per key."),
    ] = None,
    asymmetry_preset: Annotated[
        str | None,
        typer.Option("--asymmetry-preset", help="FastRange preset (Auto, L1, L2, L3)."),
    ] = None,
    cache_skew: Annotated[
        bool | None,
        typer.Option("--cache-skew/--no-cache-skew", help="Override FastRange skew."),
    ] = None,
    disable_odd_seeds: Annotated[
        bool,
        typer.Option(
            "--disable-odd-seeds",
            help="Disable odd multiplicative seed biasing (use raw RNG seeds).",
        ),
    ] = False,
    prefetch: Annotated[
        bool,
        typer.Option(
            "--prefetch",
            help="Enable 2-stage software-prefetched batch lookup.",
        ),
    ] = False,
) -> None:
    """Build and verify an online table (chm01 or compact pilot_mphf) from .keys."""
    from array import array

    if key_size_bytes not in (4, 8):
        typer.echo("Error: --key-size-bytes must be 4 or 8.", err=True)
        raise typer.Exit(code=2)

    raw_bytes = keys_path.read_bytes()
    if len(raw_bytes) == 0 or (len(raw_bytes) % key_size_bytes) != 0:
        typer.echo(
            f"Error: {keys_path} byte length ({len(raw_bytes)}) is not a "
            f"non-zero multiple of {key_size_bytes}.",
            err=True,
        )
        raise typer.Exit(code=2)

    typecode = "I" if key_size_bytes == 4 else "Q"
    key_buf = array(typecode)
    key_buf.frombytes(raw_bytes)
    width_lit: Literal[4, 8] = 4 if key_size_bytes == 4 else 8

    effective_algorithm = (
        algorithm
        if algorithm is not None
        else (
            TableAlgorithm.Chm01
            if (
                bipartite
                or fast_range
                or bank1_ratio is not None
                or bank2_ratio is not None
                or asymmetry_preset is not None
                or cache_skew is not None
                or disable_odd_seeds
                or hash_function is not None
            )
            else TableAlgorithm.PilotMphf
        )
    )
    layout = _fast_range_override(fast_range, no_fast_range)

    try:
        with build_table(
            memoryview(key_buf),
            algorithm=effective_algorithm,
            hash_function=hash_function or GoodHashFunction.XorShiftMultiplyRX,
            bipartite=bipartite,
            fast_range=layout,
            bank1_ratio=bank1_ratio,
            bank2_ratio=bank2_ratio,
            asymmetry_preset=asymmetry_preset,
            cache_skew=cache_skew,
            disable_odd_seeds=disable_odd_seeds,
            prefetch=prefetch,
            deep_prefetch_batch=False,
            key_size_bytes=width_lit,
            exact=False,
        ) as table:
            indexes = table.index_many(memoryview(key_buf))
            if len(indexes) != len(set(indexes)):
                typer.echo("Verification failed: duplicate index detected.", err=True)
                raise typer.Exit(code=1)
            if table.algorithm == TableAlgorithm.PilotMphf and any(
                idx < 0 or idx >= table.key_count for idx in indexes
            ):
                typer.echo(
                    "Verification failed: pilot_mphf index out of "
                    "[0, key_count) range.",
                    err=True,
                )
                raise typer.Exit(code=1)
            typer.echo(
                f"algorithm={table.algorithm.value} keys={table.key_count} "
                f"bytes={table.table_size_bytes} "
                f"bits_per_key={table.bits_per_key:.3f}"
            )
    except typer.Exit:
        raise
    except (ValueError, RuntimeError, TypeError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


@app.command("advise")
def advise(
    preset: Annotated[
        str | None,
        typer.Option(
            "--preset",
            help="Start from a named workload preset (use --list-presets to inspect).",
        ),
    ] = None,
    workload_fit: Annotated[
        str | None,
        typer.Option(
            "--workload-fit",
            help=(
                "Workload fit check: static-reused, mutable-dynamic, "
                "dense-contiguous, ephemeral-oneshot, boolean-filter-only, "
                "cidr-hierarchical-lpm, spatial-3d-grid, or range-ordered-scan."
            ),
        ),
    ] = None,
    lifecycle: Annotated[
        str | None,
        typer.Option(
            "--lifecycle",
            help=(
                "Build/load lifecycle: offline-codegen, online-jit, "
                "persistent-mmap, gpu-device, or hardware-rtl."
            ),
        ),
    ] = None,
    membership: Annotated[
        str | None,
        typer.Option(
            "--membership",
            help="Membership contract: guaranteed-member or checked-exact.",
        ),
    ] = None,
    key_domain: Annotated[
        str | None,
        typer.Option(
            "--key-domain",
            help=(
                "Key domain: u32-nonzero, u32-with-zero, u32-clustered, "
                "u64-sparse, u64-dense, u128-wide, byte-strings, or "
                "string-prefixes."
            ),
        ),
    ] = None,
    key_count_band: Annotated[
        str | None,
        typer.Option(
            "--key-count-band",
            help="Cardinality band: tiny, small, medium, or large.",
        ),
    ] = None,
    key_count: Annotated[
        int | None,
        typer.Option(
            "--key-count",
            min=1,
            max=4_294_967_295,
            help="Exact expected distinct key count for footprint/cache sizing.",
        ),
    ] = None,
    priority: Annotated[
        str | None,
        typer.Option(
            "--priority",
            help=(
                "Optimization priority: scalar-latency, memory-footprint, "
                "batch-throughput, cache-locality, or fast-build."
            ),
        ),
    ] = None,
    platform: Annotated[
        str | None,
        typer.Option(
            "--platform",
            help="Target platform: x86_64, arm64, cuda, or portable.",
        ),
    ] = None,
    probe_pattern: Annotated[
        str | None,
        typer.Option(
            "--probe-pattern",
            help=(
                "Query pattern: single-random, skewed-hotset, "
                "sequential-window, or vector-batch."
            ),
        ),
    ] = None,
    host_language: Annotated[
        str | None,
        typer.Option(
            "--host-language",
            help="Consumer surface: c-cpp, python, cuda-cpp, rust, or cli-only.",
        ),
    ] = None,
    schema: Annotated[
        bool,
        typer.Option(
            "--schema",
            help="Emit the full machine-readable decision-tree catalog as JSON.",
        ),
    ] = False,
    list_presets: Annotated[
        bool,
        typer.Option(
            "--list-presets",
            help="List available workload presets and exit.",
        ),
    ] = False,
    output_format: Annotated[
        Literal["markdown", "json"],
        typer.Option(
            "--format",
            help="Output format (use 'json' for agent and tool automation).",
        ),
    ] = "markdown",
) -> None:
    """Recommend PerfectHash algorithms, flags, and snippets for a workload."""
    catalog = load_advisor_catalog()
    if schema:
        typer.echo(catalog.model_dump_json(indent=2))
        raise typer.Exit()

    if list_presets:
        if output_format == "json":
            payload = [p.model_dump() for p in catalog.presets]
            import json as _json

            typer.echo(_json.dumps(payload, indent=2))
        else:
            for item in catalog.presets:
                typer.echo(f"{item.id:25s}  {item.title} ({item.key_count:,} keys)")
                typer.echo(f"  {item.summary}")
        raise typer.Exit()

    raw_answers = {
        "workload_fit": workload_fit,
        "lifecycle": lifecycle,
        "membership": membership,
        "key_domain": key_domain,
        "key_count_band": key_count_band,
        "priority": priority,
        "platform": platform,
        "probe_pattern": probe_pattern,
        "host_language": host_language,
    }
    provided = {k: v for k, v in raw_answers.items() if v is not None}

    try:
        recommendation = advise_configuration(
            preset=preset,
            answers=provided,
            key_count=key_count,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if output_format == "json":
        typer.echo(recommendation.model_dump_json(indent=2))
    else:
        typer.echo(format_recommendation_markdown(recommendation))
    raise typer.Exit()


def _inspect_runtime_bundle(source: Path | bytes) -> WasmBundleMetadata:
    """Check the core's runtime limits before reporting or repacking a bundle."""
    meta = inspect_wasm_bundle(source)
    count = meta.number_of_keys
    if (
        count > 1 << 26
        or (meta.algorithm_id == 1 and count >= meta.number_of_table_elements)
        or (meta.algorithm_id == 2 and count > 64 * meta.number_of_table_elements)
    ):
        raise ValueError("Infeasible key count for the WASM table geometry")
    return meta


def _wasm_pack_paths(
    input_path: Path, output_path: Path, emit_mjs: bool
) -> tuple[Path, Path | None]:
    # Derive both names from the requested path before following symlinks.
    source = Path(os.path.realpath(input_path))
    bundle = Path(os.path.realpath(output_path))
    loader = (
        Path(os.path.realpath(output_path.with_suffix(".mjs"))) if emit_mjs else None
    )
    inputs = [source]
    if source.is_dir():
        inputs.extend(source.glob("*_CppHeaderOnly.hpp"))
    for target in (bundle, loader):
        if target is None:
            continue
        if target in inputs or (
            target.exists() and any(target.samefile(p) for p in inputs)
        ):
            raise ValueError(f"Output would overwrite an input: {target}")
        if target.is_dir():
            raise ValueError(f"Expected an output file: {target}")
    if loader is not None and (
        loader == bundle
        or output_path.suffix.lower() == ".mjs"
        or (loader.exists() and bundle.exists() and loader.samefile(bundle))
    ):
        raise ValueError("--emit-mjs requires distinct bundle and loader paths")
    return bundle, loader


@wasm_app.command("pack")
def wasm_pack(
    input_path: Annotated[
        Path,
        typer.Argument(
            help=(
                "Path to a .keys/.txt key file, *_CppHeaderOnly.hpp file, "
                "or PerfectHashCreate output directory."
            )
        ),
    ],
    output_path: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output .phwasm bundle file path.",
        ),
    ],
    algorithm: Annotated[
        WasmAlgorithmMode,
        typer.Option(
            "--algorithm",
            help="Solver algorithm for raw keys (chm01 or compact_pilot).",
        ),
    ] = "chm01",
    hash_function: Annotated[
        GoodHashFunction,
        typer.Option(
            "--hash-function",
            case_sensitive=True,
            help=(
                "Curated Chm01 hash function name. "
                f"Supported values: {', '.join(GOOD_HASH_FUNCTION_NAMES)}."
            ),
        ),
    ] = GoodHashFunction.XorShiftMultiplyRX,
    layout: Annotated[
        WasmLayoutMode | None,
        typer.Option(
            "--layout",
            help="Chm01 layout (default fastrange).",
        ),
    ] = None,
    fast_range: FastRange = False,
    no_fast_range: NoFastRange = False,
    key_size_bytes: Annotated[
        int | None,
        typer.Option(
            "--key-size-bytes",
            help="Explicit key width in bytes (4 or 8) when reading binary .keys.",
        ),
    ] = None,
    include_keys: Annotated[
        bool,
        typer.Option(
            "--include-keys/--no-include-keys",
            help="Embed original keys for browser verification and benchmarking.",
        ),
    ] = True,
    max_solve_attempts: Annotated[
        int | None,
        typer.Option(
            "--max-solve-attempts",
            min=1,
            help=(
                "Maximum solve attempts when solving from raw keys "
                "(defaults to 4096 for MultiplyShiftR/RX & Mulshrolate2RX/4RX, "
                "512 for XorShift hashes)."
            ),
        ),
    ] = None,
    rng_seed: Annotated[
        int,
        typer.Option(
            "--rng-seed",
            help="Deterministic 64-bit RNG seed when solving from raw keys.",
        ),
    ] = 12345,
    emit_mjs: Annotated[
        bool,
        typer.Option(
            "--emit-mjs",
            help="Also write a companion <output>.mjs ES module loader.",
        ),
    ] = False,
    output_format: Annotated[
        Literal["markdown", "json"],
        typer.Option(
            "--format",
            help="Summary output format.",
        ),
    ] = "markdown",
) -> None:
    """Pack a PerfectHash table or key set into a portable .phwasm bundle."""
    if key_size_bytes not in (None, 4, 8):
        raise typer.BadParameter("--key-size-bytes must be 4 or 8")
    width = cast(Literal[4, 8] | None, key_size_bytes)

    override = _fast_range_override(fast_range, no_fast_range)
    if algorithm == "compact_pilot" and (override or layout is not None):
        raise typer.BadParameter("--layout and --fast-range require chm01")
    if layout is None:
        layout = "classic" if override is False else "fastrange"
    elif override is not None and override != layout.startswith("fastrange"):
        raise typer.BadParameter("--layout conflicts with FastRange selection")

    try:
        bundle_path, mjs_path = _wasm_pack_paths(input_path, output_path, emit_mjs)
        bundle = pack_wasm_bundle(
            input_path,
            algorithm=algorithm,
            hash_function=hash_function,
            layout=layout,
            key_size_bytes=width,
            include_keys=include_keys,
            max_solve_attempts=max_solve_attempts,
            rng_seed=rng_seed,
        )
        meta = _inspect_runtime_bundle(bundle)
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        bundle_path.write_bytes(bundle)
        if mjs_path is not None:
            mjs_path.write_text(
                emit_esm_loader_snippet(output_path.name),
                encoding="utf-8",
            )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if output_format == "json":
        typer.echo(meta.model_dump_json(indent=2))
    else:
        typer.echo(format_wasm_bundle_markdown(meta))
    raise typer.Exit()


@wasm_app.command("inspect")
def wasm_inspect(
    bundle_path: Annotated[
        Path,
        typer.Argument(help="Path to a .phwasm bundle file."),
    ],
    output_format: Annotated[
        Literal["markdown", "json"],
        typer.Option(
            "--format",
            help="Summary output format.",
        ),
    ] = "markdown",
) -> None:
    """Inspect a .phwasm binary bundle header and geometry."""
    try:
        meta = _inspect_runtime_bundle(bundle_path)
    except (FileNotFoundError, OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if output_format == "json":
        typer.echo(meta.model_dump_json(indent=2))
    else:
        typer.echo(format_wasm_bundle_markdown(meta))
    raise typer.Exit()


def main(argv: Sequence[str] | None = None) -> int:
    args = list(argv) if argv is not None else None
    if args == []:
        args = ["--help"]

    # Let Typer render usage errors, including options with missing values.
    # The console script and callers of main() both expect an integer.
    try:
        app(prog_name="ph", args=args)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        raise
    return 0
