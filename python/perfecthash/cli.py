from __future__ import annotations

import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, cast

import typer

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
from .hash_functions import GOOD_HASH_FUNCTION_NAMES, GoodHashFunction
from .models import BulkCreateRequest, CreateRequest
from .table import TableAlgorithm, build_table
from .wasm import (
    WasmAlgorithmMode,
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
    hash_function: Annotated[
        GoodHashFunction,
        typer.Option(
            "--hash-function",
            case_sensitive=True,
            help=(
                "Curated supported hash function name. "
                f"Supported values: {', '.join(GOOD_HASH_FUNCTION_NAMES)}."
            ),
        ),
    ],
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
    fast_range: Annotated[
        bool,
        typer.Option(
            "--fast-range",
            help="Emit the C CLI --UseFastRange flag.",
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
    if binary_only and compile_:
        raise typer.BadParameter("--binary-only cannot be combined with --compile")
    request = CreateRequest(
        keys_path=keys_path,
        output_dir=output_dir,
        hash_function=hash_function,
        maximum_concurrency=maximum_concurrency,
        key_size_bytes=_offline_key_size(key_size_bytes),
        disable_implicit_key_downsizing=disable_implicit_key_downsizing,
        compile=compile_,
        binary_only=binary_only,
        skip_test_after_create=skip_test_after_create,
        disable_csv_output_file=disable_csv_output_file,
        do_not_try_use_hash16_impl=do_not_try_use_hash16_impl,
        use_bipartite_graph=bipartite,
        use_fast_range=fast_range,
        disable_odd_seeds=disable_odd_seeds,
        graph_impl=graph_impl,
        max_solve_time_in_seconds=max_solve_time_in_seconds,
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
    hash_function: Annotated[
        GoodHashFunction,
        typer.Option(
            "--hash-function",
            case_sensitive=True,
            help=(
                "Curated supported hash function name. "
                f"Supported values: {', '.join(GOOD_HASH_FUNCTION_NAMES)}."
            ),
        ),
    ],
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
    fast_range: Annotated[
        bool,
        typer.Option(
            "--fast-range",
            help="Emit the C CLI --UseFastRange flag.",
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
    if binary_only and compile_:
        raise typer.BadParameter("--binary-only cannot be combined with --compile")
    request = BulkCreateRequest(
        keys_dir=keys_dir,
        text_keys=text_keys,
        output_dir=output_dir,
        hash_function=hash_function,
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
        use_fast_range=fast_range,
        disable_odd_seeds=disable_odd_seeds,
        graph_impl=graph_impl,
        max_solve_time_in_seconds=max_solve_time_in_seconds,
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
            case_sensitive=False,
            help="chm01 or pilot_mphf (~2.65-2.68 bits/key when sharded).",
        ),
    ] = None,
    hash_function: Annotated[
        GoodHashFunction | None,
        typer.Option(
            "--hash-function",
            case_sensitive=True,
            help=(
                "Curated hash function (for chm01; selects chm01 when "
                "--algorithm is omitted)."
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
    fast_range: Annotated[
        bool,
        typer.Option("--fast-range", help="Enable Lemire FastRange sizing."),
    ] = False,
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
    effective_hash = (
        hash_function if hash_function is not None else GoodHashFunction.Mulshrolate2RX
    )

    try:
        with build_table(
            memoryview(key_buf),
            algorithm=effective_algorithm,
            hash_function=effective_hash,
            bipartite=bipartite,
            fast_range=fast_range,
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
                "Key domain: u32-nonzero, u32-with-zero, u64-sparse, "
                "u64-dense, u128-wide, byte-strings, or string-prefixes."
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
        WasmLayoutMode,
        typer.Option(
            "--layout",
            help="Chm01 layout (fastrange, fastrange_skew, classic, bipartite).",
        ),
    ] = "fastrange",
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

    try:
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
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(bundle)
        if emit_mjs:
            mjs_path = output_path.with_suffix(".mjs")
            mjs_path.write_text(
                emit_esm_loader_snippet(output_path.name),
                encoding="utf-8",
            )
        meta = inspect_wasm_bundle(bundle)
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
        meta = inspect_wasm_bundle(bundle_path)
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
