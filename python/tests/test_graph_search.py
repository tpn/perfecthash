# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Offline graph search and layout options shared by create and bulk-create."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from perfecthash.c_argv import render_bulk_create_c_argv, render_create_c_argv
from perfecthash.cli import app
from perfecthash.models import (
    BEST_COVERAGE_TYPE_NAMES,
    BulkCreateRequest,
    CreateRequest,
)

HEADER = Path(__file__).resolve().parents[2] / "include/PerfectHash/PerfectHash.h"
COMMON = {"output_dir": "out", "hash_function": "MultiplyShiftR"}
COMMANDS = ("create", "bulk-create")
RUNNER = CliRunner()


def _create(**options: object) -> CreateRequest:
    return CreateRequest.model_validate({"keys_path": "keys", **COMMON, **options})


def _bulk(**options: object) -> BulkCreateRequest:
    return BulkCreateRequest.model_validate({"keys_dir": "keys", **COMMON, **options})


@pytest.mark.skipif(not HEADER.is_file(), reason="Requires the native header")
def test_all_native_predicates_and_target_types() -> None:
    header = HEADER.read_text(encoding="utf-8")
    table = header.split("#define LEGACY_BEST_COVERAGE_TYPE_TABLE", 1)[1].split(
        "#define BEST_COVERAGE_TYPE_TABLE(", 1
    )[0]
    names = [
        direction + name
        for name, direction in re.findall(r"ENTRY\((\w+), (Highest|Lowest)", table)
    ]
    assert len(names) == 79
    assert sorted(BEST_COVERAGE_TYPE_NAMES) == sorted(names)

    def types_for(function: str) -> set[str]:
        body = header.split(f"\n{function}(", 1)[1].split("\n}", 1)[0]
        return set(re.findall(r"BestCoverageType(\w+)Id", body))

    doubles = types_for("DoesBestCoverageTypeUseDouble")
    wide = types_for("DoesBestCoverageTypeUseULongLong")
    subsets = types_for("DoesBestCoverageTypeRequireKeysSubset")
    endpoints = types_for("DoesBestCoverageTypeRequireHostVertexPairs")
    assert (len(doubles), len(wide), len(subsets), len(endpoints)) == (14, 8, 17, 16)
    for name in names:
        target = 1.25 if name in doubles else 2**64 - 1 if name in wide else 2**32 - 1
        options = {
            "find_best_graph": True,
            "best_coverage_type": name,
            "best_coverage_target_value": target,
        }
        if name in subsets:
            with pytest.raises(ValidationError):
                _bulk(**options)
            with pytest.raises(ValidationError):
                _create(**options)
        else:
            args = render_bulk_create_c_argv(_bulk(**options))
            assert f"--BestCoverageType={name}" in args
        if name in subsets or name in endpoints:
            args = render_create_c_argv(_create(**options, keys_subset=[0, 7]))
            assert "--KeysSubset=0,7" in args
        else:
            with pytest.raises(ValidationError):
                _create(**options, keys_subset=[0, 7])
            args = render_create_c_argv(_create(**options))
        # ExtractArg decodes the target using the preceding predicate.
        assert args.index(f"--BestCoverageType={name}") < args.index(
            f"--BestCoverageTargetValue={target}"
        )


def _cli(command: str, options: str, *, valid: bool = True) -> list[str]:
    result = RUNNER.invoke(
        app,
        [
            command,
            "keys",
            "out",
            "--hash-function",
            "MultiplyShiftR",
            "--emit-c-argv",
            *shlex.split(options),
        ],
    )
    assert result.exit_code == (0 if valid else 2), result.output
    if not valid:
        assert "PerfectHashCreate " not in result.output
        assert "PerfectHashBulkCreate " not in result.output
        return []
    return shlex.split(result.stdout)


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize(
    "options,expected",
    [
        (
            "--find-best-graph --best-coverage-attempts 8 --max-attempts 4096 "
            "--best-coverage-target-value 12.25 "
            "--best-coverage-type LowestWindowedEndpointPages "
            "--max-number-of-equal-best-graphs 6 --use-key-delta-pre-filter "
            "--min-number-of-keys-for-find-best-graph 1",
            "--FindBestGraph --BestCoverageAttempts=8 --MaxAttempts=4096 "
            "--BestCoverageType=LowestWindowedEndpointPages "
            "--BestCoverageTargetValue=12.25 --MaxNumberOfEqualBestGraphs=6 "
            "--UseKeyDeltaPreFilter --MinNumberOfKeysForFindBestGraph=1",
        ),
        (
            "--find-best-graph --best-coverage-type LowestSimulatedDtlbMisses "
            "--best-coverage-dtlb-entries 16 --fixed-attempts 7",
            "--FindBestGraph --BestCoverageType=LowestSimulatedDtlbMisses "
            "--BestCoverageDtlbEntries=16 --FixedAttempts=7",
        ),
        (
            "--find-best-graph --best-coverage-type HighestEndpointReadConcentration "
            "--best-coverage-target-value 9007199254740993",
            "--FindBestGraph --BestCoverageType=HighestEndpointReadConcentration "
            "--BestCoverageTargetValue=9007199254740993",
        ),
        (
            "--tune-best-graph --tune-best-graph-order Random "
            "--best-graph-shortlist-count 5 --best-coverage-dtlb-entries 256 "
            "--key-size-bytes 8 --max-attempts 4096",
            "--TuneBestGraph --TuneBestGraphOrder=Random "
            "--BestGraphShortlistCount=5 --BestCoverageDtlbEntries=256 "
            "--KeySizeInBytes=8 --MaxAttempts=4096",
        ),
        (
            "--tune-best-graph-with-score --tune-best-graph-order Auto "
            "--best-graph-shortlist-count 3",
            "--TuneBestGraphWithScore --TuneBestGraphOrder=Auto "
            "--BestGraphShortlistCount=3",
        ),
        (
            "--tune-best-graph-with-score --tune-best-graph-order Sorted "
            "--best-coverage-type LowestWindowedEndpointCacheLines",
            "--TuneBestGraphWithScore --TuneBestGraphOrder=Sorted "
            "--BestCoverageType=LowestWindowedEndpointCacheLines",
        ),
        (
            "--fast-range --table-elements 8192 --max-solve-attempts 4096",
            "--UseFastRange --TableElements=8192 --MaxSolveAttempts=4096",
        ),
        (
            "--fast-range-bank1-ratio 0.44 --fast-range-bank2-elements 4096 "
            "--disable-cache-skew",
            "--FastRangeBank1Ratio=0.44 --FastRangeBank2Elements=4096 "
            "--DisableCacheSkew",
        ),
        (
            "--fast-range-bank2-ratio 2.5 --fast-range-bank1-elements 512 "
            "--use-cache-skew",
            "--FastRangeBank2Ratio=2.5 --FastRangeBank1Elements=512 --UseCacheSkew",
        ),
    ],
)
def test_offline_arguments(command: str, options: str, expected: str) -> None:
    args = _cli(command, options)
    assert sorted(args[7:]) == sorted(expected.split())


@pytest.mark.parametrize("preset", ["None", "Auto", "L1", "L2", "L3"])
def test_preset(preset: str) -> None:
    args = _cli("create", f"--fast-range --fast-range-asymmetry-preset {preset}")
    assert f"--FastRangeAsymmetryPreset={preset}" in args


def test_hot_gpu_probes() -> None:
    args = _cli(
        "create",
        "--algorithm Chm02 --maximum-concurrency 1 --find-best-graph "
        "--best-coverage-type LowestGpuSectorsThenCacheLines --fixed-attempts 12 "
        "--keys-subset 0,42,4294967295",
    )
    assert args[3] == "Chm02"
    assert "--CuConcurrency=1" in args
    assert "--BestCoverageType=LowestGpuSectorsThenCacheLines" in args
    assert "--KeysSubset=0,42,4294967295" in args


@pytest.mark.parametrize(
    "values",
    [
        "",
        "0,",
        "2,,3",
        "1,1",
        "3,2",
        "-1",
        "1.5",
        "a",
        "4294967296",
        [],
        [1, 1],
        [3, 1],
        [False],
        [-1],
        [0.5],
        [2**32],
    ],
)
def test_invalid_subset(values: object) -> None:
    with pytest.raises(ValidationError):
        _create(keys_subset=values, tune_best_graph=True)


def test_subset_is_create_only() -> None:
    with pytest.raises(ValidationError):
        _bulk(keys_subset=[1])
    _cli("bulk-create", "--keys-subset 1,2", valid=False)
    _cli("create", "--tune-best-graph --keys-subset 2,1", valid=False)
    probes = (
        "--find-best-graph --best-coverage-type LowestWindowedEndpointPages "
        "--fixed-attempts 10 --key-size-bytes 8 --keys-subset 1,2"
    )
    assert "--KeysSubset=1,2" in _cli("create", probes)
    _cli("create", f"{probes} --disable-implicit-key-downsizing", valid=False)


@pytest.mark.parametrize("command", COMMANDS)
def test_target_takes_precedence_over_improvements(command: str) -> None:
    options = (
        "--find-best-graph --best-coverage-type HighestRank "
        "--best-coverage-target-value 2 --best-coverage-attempts 1"
    )
    _cli(command, options, valid=False)
    for limit in (
        "--max-attempts 10",
        "--fixed-attempts 10",
        "--max-solve-time-in-seconds 1",
    ):
        assert "--BestCoverageTargetValue=2.0" in _cli(command, f"{options} {limit}")


@pytest.mark.parametrize("command", COMMANDS)
def test_key_delta_filter_uses_original_input_keys(command: str) -> None:
    delta = "--use-key-delta-pre-filter"
    assert "--UseKeyDeltaPreFilter" in _cli(command, f"--tune-best-graph {delta}")
    options = f"--find-best-graph --fixed-attempts 4 {delta}"
    window = f"{options} --best-coverage-type LowestWindowedEndpointCacheLines"
    assert "--UseKeyDeltaPreFilter" in _cli(command, f"{window} --key-size-bytes 4")
    _cli(command, delta, valid=False)
    _cli(command, f"{window} --algorithm Chm02", valid=False)
    _cli(command, f"{window} --key-size-bytes 8", valid=False)
    _cli(
        command,
        f"{options} --best-coverage-type HighestEndpointReadConcentration",
        valid=False,
    )
    with pytest.raises(ValidationError, match="--use-key-delta-pre-filter"):
        _create(
            hash_function="XorShiftMultiplyRX",
            tune_best_graph=True,
            use_key_delta_pre_filter=True,
        )


def test_hot_probes_must_affect_ranking_or_timing() -> None:
    options = "--best-coverage-type HighestGpuSectorScore --keys-subset 1,2"
    _cli("create", f"--find-best-graph --fixed-attempts 10 {options}", valid=False)
    assert "--KeysSubset=1,2" in _cli("create", f"--tune-best-graph {options}")


def test_subset_layout_and_target_normalization() -> None:
    args = _cli(
        "create",
        "--find-best-graph --keys-subset '0, 42' --fast-range --table-elements 65120 "
        "--best-coverage-type LowestNumberOfPagesUsedByKeysSubset "
        "--best-coverage-target-value 0.0",
    )
    assert "--KeysSubset=0,42" in args
    assert "--BestCoverageTargetValue=0" in args
    assert "--TableElements=65120" in args


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize(
    "options",
    [
        "--find-best-graph --fixed-attempts 1",
        "--find-best-graph --best-coverage-type HighestScore --max-attempts 10",
        "--find-best-graph --best-coverage-type MadeUp --fixed-attempts 2",
        "--find-best-graph --best-coverage-type LowestGpuSectorsThenCacheLines "
        "--fixed-attempts 10",
        "--find-best-graph --best-coverage-type HighestScore "
        "--best-coverage-attempts 0",
        "--find-best-graph --best-coverage-type HighestScore "
        "--best-coverage-target-value 1.1",
        "--tune-best-graph --best-coverage-type HighestRank "
        "--best-coverage-target-value nan",
        "--tune-best-graph --best-coverage-type HighestRank "
        "--best-coverage-target-value 1e-9999",
        "--tune-best-graph --best-coverage-type HighestScore "
        "--best-coverage-target-value 1__2",
        "--tune-best-graph --best-coverage-type HighestScore "
        "--best-coverage-target-value 18446744073709551616",
        "--tune-best-graph --best-coverage-type HighestNumberOfUsedPages "
        "--best-coverage-target-value 4294967296",
        "--tune-best-graph --best-coverage-dtlb-entries 15",
        "--tune-best-graph --best-coverage-dtlb-entries 257",
        "--tune-best-graph --max-number-of-equal-best-graphs 0",
        "--tune-best-graph --min-number-of-keys-for-find-best-graph 0",
        "--algorithm Chm02 --tune-best-graph",
        "--algorithm Chm02 --tune-best-graph-with-score",
        "--key-size-bytes 8 --disable-implicit-key-downsizing --tune-best-graph",
        "--key-size-bytes 8 --disable-implicit-key-downsizing --binary-only",
        "--tune-best-graph-order Random",
        "--tune-best-graph --tune-best-graph-order Mixed",
        "--best-graph-shortlist-count 3",
        "--tune-best-graph --best-graph-shortlist-count 4",
        "--tune-best-graph-with-score --best-graph-shortlist-count 5",
        "--tune-best-graph-with-score --best-coverage-type HighestScore",
        "--max-solve-attempts 1 --find-best-graph --best-coverage-type HighestScore "
        "--best-coverage-attempts 2",
        "--max-solve-attempts 1 --tune-best-graph",
        "--max-solve-attempts 1 --tune-best-graph-with-score",
        "--max-solve-attempts 1 --fixed-attempts 2",
        "--max-solve-attempts 1 --max-attempts 2",
        "--fixed-attempts 1 --max-attempts 2",
        "--max-solve-attempts 4294967296",
        "--max-attempts 0",
        "--fixed-attempts 0",
        "--table-elements 0",
        "--table-elements 8",
        "--table-elements 96",
        "--fast-range --table-elements 96",
        "--fast-range-asymmetry-preset Auto --graph-impl 2",
        "--use-cache-skew",
        "--best-coverage-type HighestScore",
        "--best-coverage-attempts 8",
        "--fast-range-asymmetry-preset L4",
        "--fast-range-bank1-ratio 0",
        "--fast-range-bank2-ratio inf",
        "--fast-range-bank1-elements -1",
        "--fast-range-bank2-elements 0",
        "--fast-range-bank1-elements 32 --fast-range-bank1-ratio 1.1",
        "--fast-range-bank2-elements 32 --fast-range-bank2-ratio 1.1",
        "--fast-range-asymmetry-preset Auto --fast-range-bank2-elements 32",
        "--fast-range-asymmetry-preset L1 --fast-range-bank1-ratio 0.5",
        "--fast-range --use-cache-skew --disable-cache-skew",
        "--table-elements 128 --fast-range --use-cache-skew",
        "--table-elements 128 --fast-range --disable-cache-skew",
        "--table-elements 128 --fast-range-asymmetry-preset None",
        "--table-elements 128 --fast-range-asymmetry-preset L3",
        "--table-elements 128 --fast-range-bank1-elements 32",
        "--table-elements 128 --fast-range-bank2-ratio 1.1",
    ],
)
def test_invalid_offline_arguments(command: str, options: str) -> None:
    _cli(command, options, valid=False)
