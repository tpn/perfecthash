# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from perfecthash import (
    GOOD_HASH_FUNCTIONS,
    advise_configuration,
    load_advisor_catalog,
)
from perfecthash.advisor import format_recommendation_markdown
from perfecthash.cli import app, main

REPO_ROOT = Path(__file__).resolve().parents[2]
HAS_REPO_TREE = (REPO_ROOT / "docs" / "guide").is_dir() and (
    REPO_ROOT / "examples"
).is_dir()
RUNNER = CliRunner()


def test_catalog_integrates_real_repo_paths_and_hashes() -> None:
    catalog = load_advisor_catalog()
    assert catalog.schema_version == "1.1.0"
    assert len(catalog.questions) == 9
    assert len(catalog.exit_ramps) == 7
    assert len(catalog.caution_rules) == 3
    assert len(catalog.presets) >= 12
    assert len(catalog.pipeline_stages) == 6

    good_names = {h.value for h in GOOD_HASH_FUNCTIONS}
    for preset in catalog.presets:
        if HAS_REPO_TREE:
            doc, _, anchor = preset.doc_path.partition("#")
            source = REPO_ROOT / "docs" / "guide" / doc.rstrip("/") / "index.qmd"
            assert source.is_file(), f"Missing guide: {preset.doc_path}"
            if anchor:
                assert f"{{#{anchor}}}" in source.read_text(encoding="utf-8")
            example_dir = REPO_ROOT / preset.example_path
            assert example_dir.is_dir(), f"Missing example dir: {preset.example_path}"

        rec = advise_configuration(preset=preset.id)
        assert rec.preset_id == preset.id
        assert rec.hash_function in good_names
        assert rec.selected_footprint.total_bytes >= rec.selected_footprint.index_bytes
        if HAS_REPO_TREE:
            for ex in rec.relevant_examples:
                assert (REPO_ROOT / ex).is_dir(), f"Missing recommended example: {ex}"


def test_partial_answers_report_next_questions_for_agents() -> None:
    rec = advise_configuration(
        answers={
            "key_domain": "u64-dense",
            "membership": "checked-exact",
        },
        key_count=1_500_000,
    )
    assert rec.algorithm == "CompactPilot"
    assert rec.compact_pilot is True
    assert rec.checked_membership is True
    assert "key_domain" in rec.answered_questions
    assert "membership" in rec.answered_questions
    assert "key_count_band" in rec.answered_questions
    assert "key_count_band" not in rec.next_questions
    assert "lifecycle" in rec.next_questions
    assert rec.snippets.c_cpp.index("PhOnlineJitGetHashAbiVersion()") < (
        rec.snippets.c_cpp.index("PhOnlineJitOpen(")
    )
    assert "PH_ONLINE_JIT_CREATE_FLAGS CreateFlags = {0};" in rec.snippets.c_cpp
    assert "CreateFlags.CompactPilot = 1;" in rec.snippets.c_cpp
    assert "&CreateFlags, &Table" in rec.snippets.c_cpp
    assert "PH_ONLINE_JIT_COMPILE_FLAGS CompileFlags = {0};" in rec.snippets.c_cpp
    assert "CompileFlags.DeepPrefetchBatch = 1;" in rec.snippets.c_cpp
    assert "&CompileFlags, NULL, NULL" in rec.snippets.c_cpp
    assert "Opts.Flags.OrderedKeys = 1;" in rec.snippets.cuda_cpp
    assert "Opts.Flags.SlotToRowId = 1;" in rec.snippets.cuda_cpp
    assert "PhOnlineJitLookupExact64" in rec.snippets.c_cpp


@pytest.mark.parametrize("domain,width", [("u32-nonzero", 32), ("u64-sparse", 64)])
@pytest.mark.parametrize(
    "pattern,checked,lookup",
    [
        ("single-random", False, "Index{width}"),
        ("vector-batch", False, "Index{width}Batch"),
        ("single-random", True, "LookupExact{width}"),
    ],
)
def test_online_snippet_propagates_failures(
    domain: str, width: int, pattern: str, checked: bool, lookup: str
) -> None:
    c = advise_configuration(
        answers={
            "key_domain": domain,
            "membership": "checked-exact" if checked else "guaranteed-member",
            "probe_pattern": pattern,
            "platform": "x86_64",
            "lifecycle": "online-jit",
        },
        key_count=31_016,
    ).snippets.c_cpp
    assert "Status = PhOnlineJitOpen(&Ctx);" in c
    code = "\n".join(line for line in c.splitlines() if "//" not in line)
    for call in (
        "SetMaxSolveAttempts",
        f"CreateTable{width}Ex",
        "CompileTableEx",
        lookup.format(width=width),
    ):
        assert f"if (Status == 0) {{\n    Status = PhOnlineJit{call}(" in code
    assert c.endswith(
        "PhOnlineJitReleaseTable(Table);\nPhOnlineJitClose(Ctx);\nreturn Status;"
    )


@pytest.mark.parametrize("domain,width", [("u32-nonzero", 32), ("u64-dense", 64)])
@pytest.mark.parametrize("checked", [False, True])
def test_pilot_snippet_verification(domain: str, width: int, checked: bool) -> None:
    snippets = advise_configuration(
        answers={
            "key_domain": domain,
            "membership": "checked-exact" if checked else "guaranteed-member",
            "priority": "memory-footprint",
            "platform": "cuda",
            "lifecycle": "gpu-device",
        },
        key_count=4096,
    ).snippets
    c, gpu = snippets.c_cpp, snippets.cuda_cpp
    if checked:
        assert (
            c.index(f"Status = PhOnlineJitIndex{width}(Table, Keys[Row]")
            < c.index(f"OrderedKeys{width}[Slot] = Keys[Row]")
            < c.index("SlotToRowId[Slot] = (uint32_t)Row")
            < c.index(f"PhOnlineJitLookupExact{width}(")
        )
        assert f"device_view<uint{width}_t>" in gpu
        assert "View.find(Probes[I])" in gpu
        assert "Slot == UINT32_MAX ? UINT32_MAX : Rows[Slot]" in gpu
        assert "View, Snap.SlotToRowId, Probes" in gpu
    else:
        assert "SlotToRowId" not in c + gpu
        assert f"static_mphf_ref<uint{width}_t>" in gpu
        assert "View.lookup(Probes[I])" in gpu
    assert (
        gpu.index("Status = PhOnlineJitGetCudaDeviceTable(")
        < gpu.index("!PilotView::make(View, Snap)")
        < gpu.index("Probe<<<")
        < gpu.index("cudaStreamSynchronize(")
        < gpu.index("PhOnlineJitReleaseCudaTable(")
    )


@pytest.mark.parametrize(
    "domain,width", [("u32-nonzero", 4), ("u32-clustered", 4), ("u64-sparse", 8)]
)
def test_python_batch_advice(domain: str, width: int) -> None:
    answers = {
        "key_domain": domain,
        "membership": "checked-exact",
        "host_language": "python",
        "priority": "scalar-latency",
        "probe_pattern": "vector-batch",
    }
    online = advise_configuration(
        answers={**answers, "lifecycle": "online-jit"}, key_count=2500
    )
    assert online.active_pipeline["verification"] == "checked-keys"
    assert online.selected_footprint.verify_bytes == 2500 * width * 2
    assert f"{2 * width} bytes per key" in online.snippets.python_api
    assert "table.lookup_exact_many(keys)" in online.snippets.python_api
    if width == 8:
        assert "CPU L2" in online.summary

    offline = advise_configuration(
        answers={**answers, "lifecycle": "offline-codegen"}, key_count=2500
    )
    assert offline.selected_footprint.verify_bytes == 2500 * width


@pytest.mark.parametrize(
    "lifecycle,algorithm,entry_bytes,api",
    [
        ("online-jit", "CompactPilot", 16, "table.lookup_exact_many(keys)"),
        ("offline-codegen", "Chm01", 8, "run_create_command"),
    ],
)
def test_python_portable_dense_u64(
    lifecycle: str, algorithm: str, entry_bytes: int, api: str
) -> None:
    rec = advise_configuration(
        answers={
            "host_language": "python",
            "platform": "portable",
            "lifecycle": lifecycle,
            "membership": "checked-exact",
            "probe_pattern": "vector-batch",
            "key_domain": "u64-dense",
        },
        key_count=75000,
    )
    assert rec.algorithm == algorithm
    assert rec.compact_pilot == (algorithm == "CompactPilot")
    assert rec.selected_footprint.verify_bytes == 75000 * entry_bytes
    assert api in rec.snippets.python_api
    assert rec.active_pipeline["verification"] == "checked-keys"


def test_python_host_keeps_mapped_footprint() -> None:
    preset = "persistent-columnar-elf"
    native = advise_configuration(preset=preset, key_count=75000)
    mapped = advise_configuration(
        preset=preset, answers={"host_language": "python"}, key_count=75000
    )
    assert mapped.active_pipeline["runtime"] == "mmap-view"
    assert mapped.selected_footprint == native.selected_footprint


@pytest.mark.parametrize(
    ("count", "membership", "hash_name", "probe"),
    [
        (4096, "guaranteed-member", "MultiplyShiftRX", "Index"),
        (500_000, "checked-exact", "MultiplyShiftR", "Lookup"),
    ],
)
def test_offline_native_u64(
    count: int, membership: str, hash_name: str, probe: str
) -> None:
    rec = advise_configuration(
        answers={
            "lifecycle": "offline-codegen",
            "key_domain": "u64-dense",
            "membership": membership,
            "probe_pattern": "vector-batch",
        },
        key_count=count,
    )
    assert rec.algorithm == "Chm01" and not rec.compact_pilot
    assert rec.hash_function == hash_name
    assert rec.active_pipeline["runtime"] == "aot-compiled"
    assert rec.bipartite and rec.fast_range == (count == 500_000)
    assert "--KeySizeInBytes=8" in rec.snippets.c_cli
    assert "--DisableImplicitKeyDownsizing" in rec.snippets.c_cli
    assert rec.snippets.python_cli.startswith("ph create ")
    assert "--key-size-bytes 8" in rec.snippets.python_cli
    assert "--disable-implicit-key-downsizing" in rec.snippets.python_cli
    table = f"input64_Chm01_{hash_name}_And"
    assert rec.primary_header == f"out/{table}_Native64/{table}_Unity.c"
    assert f'#include "{rec.primary_header}"' in rec.snippets.c_cpp
    assert f"**Generated C**: `{rec.primary_header}`" in format_recommendation_markdown(
        rec
    )
    assert f"_{probe}(Key)" in rec.snippets.c_cpp
    assert "run_create_command" in rec.snippets.python_api


@pytest.mark.parametrize("membership", ["guaranteed-member", "checked-exact"])
@pytest.mark.parametrize(
    ("count", "packed", "image", "tier"),
    [
        # Measured dictionary images for tiny, single-shard and sharded inputs.
        (34, 66, 4096, "CPU L1"),
        (4096, 1306, 53_248, "CPU L2"),
        (294_900, 97_962, 3_637_248, "CPU L3"),
        (500_000, 166_165, 6_168_576, "CPU L3"),
        # Layout at the uint32 count limit, without allocating the image.
        (4_294_967_295, 1_426_419_204, 52_966_027_264, "Main DRAM"),
    ],
)
def test_persistent_dense_u64_export(
    membership: str, count: int, packed: int, image: int, tier: str
) -> None:
    rec = advise_configuration(
        answers={
            "lifecycle": "persistent-mmap",
            "key_domain": "u64-dense",
            "membership": membership,
            "platform": "x86_64",
        },
        key_count=count,
    )
    assert rec.algorithm == "CompactPilot"
    assert rec.checked_membership
    assert rec.active_pipeline["verification"] == "checked-keys"
    fp = rec.selected_footprint
    assert "MPHF" in rec.summary and "row IDs" in rec.summary
    assert fp.index_bytes == packed
    assert fp.verify_bytes == count * (8 + 4)
    assert fp.total_bytes == image
    assert fp.cache_tier.startswith(tier)
    assert fp.index_bits_per_key == pytest.approx(8 * packed / count, abs=0.005)
    assert fp.total_bits_per_key == pytest.approx(8 * image / count, abs=0.005)
    for other in rec.footprints:
        if not other.selected:
            expected = count * 8 if membership == "checked-exact" else 0
            assert other.verify_bytes == expected
    assert "examples/persistent-columnar-and-elf" in rec.snippets.c_cli
    assert "dictionary build keys/input64.keys index.ph" in rec.snippets.c_cli
    assert "PerfectHashCreate" not in rec.snippets.c_cli
    assert "--BinaryOnly" not in rec.snippets.c_cli
    assert "In-memory verification only" in rec.snippets.python_cli
    assert "dictionary build" in rec.snippets.python_cli
    assert "--algorithm pilot_mphf" in rec.snippets.python_cli
    assert "examples/persistent-columnar-and-elf" in rec.snippets.cmake
    assert "--target dictionary" in rec.snippets.cmake
    assert rec.primary_header == "examples/persistent-columnar-and-elf/files.hpp"
    assert rec.primary_header in rec.snippets.c_cpp
    assert 'persistent::Mapping File("index.ph")' in rec.snippets.c_cpp
    assert "persistent::View" in rec.snippets.c_cpp
    assert "Index.Find(Key)" in rec.snippets.c_cpp
    assert "persistent::Miss" in rec.snippets.c_cpp
    assert '"dictionary", "probe", "index.ph"' in rec.snippets.python_api
    assert "0xFFFFFFFF" in rec.snippets.python_api
    compile(rec.snippets.python_api, "<dictionary probe>", "exec")
    # At 294,900 keys only the CPU MPHF fits in 96 KiB. The dictionary
    # reader consumes the exported image without building a device MPHF.
    assert "dictionary-gpu" in rec.snippets.cuda_cpp
    assert "index.ph" in rec.snippets.cuda_cpp
    assert "PhOnlineJitCreateTableFromDeviceKeys" not in rec.snippets.cuda_cpp
    assert "staging::" not in rec.snippets.cuda_cpp


@pytest.mark.parametrize(
    ("count", "and_bytes", "range_bytes"),
    [
        # Initial byte sizes of generated C arrays before any resize.
        (4, 16, 64),
        (7, 16, 64),
        (8, 16, 128),
        (9, 32, 128),
        (22, 64, 128),
        (23, 64, 192),
        (128, 256, 576),
        (129, 1024, 576),
        (32_767, 131_072, 143_488),
        (32_768, 131_072, 143_488),
        (65_536, 262_144, 282_752),
        (65_537, 1_048_576, 553_088),
    ],
)
def test_offline_native_u64_dimensions(
    count: int, and_bytes: int, range_bytes: int
) -> None:
    rec = advise_configuration(
        answers={"lifecycle": "offline-codegen", "key_domain": "u64-dense"},
        key_count=count,
    )
    sizes = {fp.id: fp.index_bytes for fp in rec.footprints}
    assert sizes["chm-and"] == and_bytes
    assert sizes["chm-fastrange"] == range_bytes
    assert rec.selected_footprint.index_bytes == (
        range_bytes if rec.fast_range else and_bytes
    )


@pytest.mark.parametrize(
    "count,size",
    [(128, 512), (32_767, 131_072), (32_768, 262_144), (65_536, 524_288)],
)
def test_runtime_and_storage(count: int, size: int) -> None:
    rec = advise_configuration(
        answers={"lifecycle": "online-jit", "key_domain": "u32-nonzero"},
        key_count=count,
    )
    assert next(fp.index_bytes for fp in rec.footprints if fp.id == "chm-and") == size


@pytest.mark.parametrize(
    "host,platform,generated_c",
    [
        ("c-cpp", "portable", True),
        ("python", "portable", True),
        ("cli-only", "portable", True),
        ("rust", "portable", False),
        ("cuda-cpp", "portable", False),
        ("c-cpp", "cuda", False),
    ],
)
def test_offline_and_storage(host: str, platform: str, generated_c: bool) -> None:
    rec = advise_configuration(
        answers={
            "lifecycle": "offline-codegen",
            "key_domain": "u32-nonzero",
            "priority": "scalar-latency",
            "host_language": host,
            "platform": platform,
        },
        key_count=32_768,
    )
    table = next(fp for fp in rec.footprints if fp.id == "chm-and")
    assert table.index_bytes == 65_536 * (2 if generated_c else 4)
    assert ("generated C" in table.label) == generated_c


@pytest.mark.parametrize(
    "domain", ["u32-nonzero", "u32-with-zero", "u64-sparse", "u64-dense", "u128-wide"]
)
@pytest.mark.parametrize("membership", ["guaranteed-member", "checked-exact"])
def test_offline_numeric_limits(domain: str, membership: str) -> None:
    answers = {
        "lifecycle": "offline-codegen",
        "key_domain": domain,
        "membership": membership,
        "platform": "portable",
    }
    for count in (1 << 30, (1 << 30) + 1, 2_000_000_000):
        rec = advise_configuration(answers=answers, key_count=count)
        assert rec.algorithm == "Chm01" and rec.fast_range
        assert "--UseFastRange" in rec.snippets.c_cli
        assert "--fast-range" in rec.snippets.python_cli
        assert any(fp.id == "chm-and" for fp in rec.footprints) == (count == 1 << 30)
    assert rec.selected_footprint.index_bytes == 4_200_000_544 * 4

    with pytest.raises(ValueError, match="2,000,000,000"):
        advise_configuration(answers=answers, key_count=2_000_000_001)


@pytest.mark.parametrize(
    ("lifecycle", "domain"),
    [
        ("offline-codegen", "u64-dense"),
        ("online-jit", "u32-nonzero"),
        ("persistent-mmap", "u32-nonzero"),
        ("gpu-device", "u32-nonzero"),
    ],
)
def test_chm_limit_cli(
    lifecycle: str, domain: str, capsys: pytest.CaptureFixture[str]
) -> None:
    result = main(
        [
            "advise",
            "--lifecycle",
            lifecycle,
            "--key-domain",
            domain,
            "--key-count",
            "2000000001",
            "--format",
            "json",
        ],
    )
    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert "2,000,000,000" in captured.err


def test_chm_limits_follow_layout() -> None:
    # The And-only RTL profile cannot switch to FastRange.
    rtl = {"lifecycle": "hardware-rtl", "key_domain": "u32-nonzero"}
    rec = advise_configuration(answers=rtl, key_count=1 << 30)
    assert rec.layout == "chm-and"
    with pytest.raises(ValueError, match="1,073,741,824"):
        advise_configuration(answers=rtl, key_count=(1 << 30) + 1)

    for lifecycle in ("online-jit", "persistent-mmap"):
        answers = {"lifecycle": lifecycle, "host_language": "rust"}
        rec = advise_configuration(answers=answers, key_count=2_000_000_000)
        assert rec.fast_range and "--UseFastRange" in rec.snippets.c_cli
        assert all(fp.id != "chm-and" for fp in rec.footprints)

    # The online CompactPilot builder bypasses the CHM vertex arrays.
    rec = advise_configuration(
        answers={"lifecycle": "online-jit", "priority": "memory-footprint"},
        key_count=2_000_000_001,
    )
    assert rec.compact_pilot and "--algorithm pilot_mphf" in rec.snippets.python_cli
    assert "PerfectHashCreate" not in rec.snippets.c_cli
    assert all(fp.id == "compact-pilot" for fp in rec.footprints)


def test_offline_sparse_u64_width() -> None:
    rec = advise_configuration(
        answers={"lifecycle": "offline-codegen", "key_domain": "u64-sparse"},
        key_count=4096,
    )
    assert rec.algorithm == "Chm01"
    assert "--KeySizeInBytes=8" in rec.snippets.c_cli
    assert "--DisableImplicitKeyDownsizing" not in rec.snippets.c_cli
    assert rec.snippets.python_cli.startswith("ph create ")
    assert "--key-size-bytes 8" in rec.snippets.python_cli
    assert "--disable-implicit-key-downsizing" not in rec.snippets.python_cli


@pytest.mark.parametrize("lifecycle", ["offline-codegen", "online-jit"])
def test_classic_pow2_snippets(lifecycle: str) -> None:
    rec = advise_configuration(
        answers={
            "lifecycle": lifecycle,
            "key_domain": "u32-nonzero",
            "host_language": "rust",
            "priority": "scalar-latency",
        },
        key_count=4096,
    )
    assert rec.algorithm == "Chm01" and not rec.fast_range and not rec.bipartite
    assert "--no-fast-range" in shlex.split(rec.snippets.python_cli, comments=True)
    assert "fast_range=False" in rec.snippets.python_api
    assert ".fast_range(false)" in rec.snippets.python_cli
    assert "Bipartite Pow2" in rec.snippets.python_cli


@pytest.mark.parametrize("count", [511, 512, 65_536, 262_144])
def test_native_u64_cache_locality_snippets(count: int) -> None:
    rec = advise_configuration(
        answers={
            "lifecycle": "offline-codegen",
            "key_domain": "u64-dense",
            "priority": "cache-locality",
        },
        key_count=count,
    )
    best = count >= 512
    assert rec.find_best_graph == best
    assert ("--FindBestGraph" in rec.snippets.c_cli) == best
    assert ("--MaxAttempts=4096" in rec.snippets.c_cli) == best
    if best:
        assert "--BestCoverageAttempts=8" in rec.snippets.c_cli
        assert f"--BestCoverageType={rec.best_coverage_type}" in rec.snippets.c_cli
    assert not rec.tune_best_graph
    assert "--TuneBestGraph" not in rec.snippets.c_cli
    assert "--tune-best-graph" not in rec.snippets.python_cli
    assert ("--find-best-graph" in rec.snippets.python_cli) == best
    assert ("find_best_graph=True" in rec.snippets.python_api) == best
    assert ("max_solve_attempts=4096" in rec.snippets.python_api) != best
    assert "first solution" not in rec.snippets.python_cli
    compile(rec.snippets.python_api, "<native create>", "exec")


@pytest.mark.parametrize(
    "lifecycle,domain,platform,count",
    [
        ("offline-codegen", "u32-nonzero", "x86_64", 511),
        ("offline-codegen", "u32-with-zero", "arm64", 512),
        ("offline-codegen", "u64-dense", "x86_64", 65_536),
        ("offline-codegen", "u64-sparse", "x86_64", 65_536),
        ("offline-codegen", "u32-clustered", "x86_64", 65_536),
        ("gpu-device", "u32-clustered", "cuda", 262_144),
        ("offline-codegen", "u128-wide", "portable", 262_144),
        ("persistent-mmap", "u32-nonzero", "arm64", 262_144),
        ("offline-codegen", "u32-nonzero", "cuda", 262_144),
        ("gpu-device", "u32-nonzero", "cuda", 262_144),
        ("hardware-rtl", "u32-nonzero", "portable", 262_144),
    ],
)
def test_advisor_create_matches_native_argv(
    lifecycle: str, domain: str, platform: str, count: int
) -> None:
    rec = advise_configuration(
        answers={
            "priority": "cache-locality",
            "lifecycle": lifecycle,
            "key_domain": domain,
            "platform": platform,
        },
        key_count=count,
    )
    command = shlex.split(rec.snippets.python_cli, comments=True)
    assert command[:2] == ["ph", "create"]
    result = RUNNER.invoke(app, [*command[1:], "--emit-c-argv"])
    assert result.exit_code == 0, result.output
    argv = shlex.split(result.stdout)
    expected = shlex.split(rec.snippets.c_cli.replace("\\\n", ""))
    expected[1:3] = [str(Path(arg)) for arg in expected[1:3]]
    assert argv[:7] == expected[:7]
    assert sorted(argv[7:]) == sorted(expected[7:])


@pytest.mark.parametrize(
    "domain,count,primary",
    [
        ("u32-nonzero", 512, "HighestNumberOfKeysWithVerticesMappingToSameCacheLine"),
        ("u32-with-zero", 512, "HighestEndpointReadConcentration"),
        ("u32-nonzero", 16_385, "HighestEndpointReadConcentration"),
    ],
)
def test_random_point_objective(domain: str, count: int, primary: str) -> None:
    rec = advise_configuration(
        answers={
            "priority": "cache-locality",
            "key_domain": domain,
            "probe_pattern": "single-random",
            "lifecycle": "offline-codegen",
        },
        key_count=count,
    )
    assert rec.best_coverage_type == primary
    assert f"--best-coverage-type {primary}" in rec.snippets.python_cli
    assert "--best-coverage-attempts 8" in rec.snippets.python_cli
    assert "--max-attempts 4096" in rec.snippets.python_cli


@pytest.mark.parametrize("lifecycle", ["offline-codegen", "persistent-mmap"])
@pytest.mark.parametrize(
    "pattern,primary,order",
    [
        ("sequential-window", "LowestWindowedEndpointCacheLines", "Sorted"),
        ("single-random", "HighestEndpointReadConcentration", "Random"),
        ("skewed-hotset", "HighestHardwareLocalityScore", "Auto"),
        ("vector-batch", "HighestHardwareLocalityScore", "Auto"),
    ],
)
@pytest.mark.parametrize("count", [65_535, 65_536])
def test_target_cpu_tuning(
    lifecycle: str, pattern: str, primary: str, order: str, count: int
) -> None:
    rec = advise_configuration(
        answers={
            "priority": "cache-locality",
            "probe_pattern": pattern,
            "lifecycle": lifecycle,
        },
        key_count=count,
    )
    tuned = count >= 65_536
    assert rec.find_best_graph and rec.best_coverage_type == primary
    assert rec.tune_best_graph == tuned
    assert rec.tune_best_graph_order == (order if tuned else None)
    assert ("--TuneBestGraph" in rec.snippets.c_cli.split()) == tuned
    assert (f"--TuneBestGraphOrder={order}" in rec.snippets.c_cli) == tuned
    assert ("--tune-best-graph" in rec.snippets.python_cli.split()) == tuned
    assert (f"--tune-best-graph-order {order}" in rec.snippets.python_cli) == tuned
    assert "--max-attempts 4096" in rec.snippets.python_cli
    assert "--max-solve-attempts" not in rec.snippets.python_cli
    if tuned:
        assert "--best-coverage-attempts" not in rec.snippets.python_cli
        assert "AB/BA" in " ".join(rec.rationale)


def test_gpu_locality_and_hot_subset() -> None:
    rec = advise_configuration(
        answers={
            "lifecycle": "gpu-device",
            "priority": "cache-locality",
            "probe_pattern": "skewed-hotset",
        },
        key_count=262_144,
    )
    assert rec.algorithm == "Chm02"
    assert rec.best_coverage_type == "HighestGpuSectorScore"
    assert not rec.tune_best_graph
    assert "--tune-best-graph" not in rec.snippets.python_cli
    assert "--algorithm Chm02" in rec.snippets.python_cli
    assert "--KeysSubset" in " ".join(rec.rationale)
    assert "LowestGpuSectorsThenCacheLines" in " ".join(rec.rationale)


@pytest.mark.parametrize(
    "priority", ["cache-locality", "batch-throughput", "fast-build"]
)
@pytest.mark.parametrize("platform", ["cuda", "x86_64"])
@pytest.mark.parametrize("count", [262_143, 262_144])
def test_asymmetry_note(priority: str, platform: str, count: int) -> None:
    rec = advise_configuration(
        answers={"priority": priority, "platform": platform},
        key_count=count,
    )
    assert rec.fast_range and not rec.tune_best_graph
    notes = [n for n in rec.notes if n.code == "fastrange-asymmetry-preset"]
    assert bool(notes) == (priority != "fast-build" and count >= 262_144)
    if notes:
        assert notes[0].severity == "info"
        assert "--FastRangeAsymmetryPreset=Auto" in notes[0].message
        assert "Keep symmetric" not in notes[0].message
        assert "PhOnlineJitSetFastRangeOptions" in notes[0].message


def test_large_fastrange_keeps_symmetric_banks() -> None:
    rec = advise_configuration(
        answers={"lifecycle": "offline-codegen", "priority": "cache-locality"},
        key_count=1_500_000_000,
    )
    assert rec.fast_range
    assert "--UseFastRange" in rec.snippets.c_cli
    assert "--FastRangeAsymmetryPreset" not in rec.snippets.c_cli
    note = next(n for n in rec.notes if n.code == "fastrange-asymmetry-preset")
    assert note.message.startswith("Keep symmetric FastRange")
    assert "uint32 vertex limit" in note.message


def test_rtl_ranking_only_scores_software_lookups() -> None:
    rec = advise_configuration(
        answers={"lifecycle": "hardware-rtl", "priority": "cache-locality"},
        key_count=65_536,
    )
    assert rec.find_best_graph and not rec.tune_best_graph
    assert "does not predict FPGA block RAM timing" in " ".join(rec.rationale)


def test_zero_key_and_fastrange_sizing_rules() -> None:
    rec_zero_small = advise_configuration(
        answers={
            "lifecycle": "online-jit",
            "membership": "guaranteed-member",
            "key_domain": "u32-with-zero",
            "priority": "scalar-latency",
        },
        key_count=4096,
    )
    assert "exact=False" in rec_zero_small.snippets.python_api
    assert "table.index_many(keys)" in rec_zero_small.snippets.python_api
    assert rec_zero_small.bipartite is True
    assert rec_zero_small.fast_range is False

    rec_fr = advise_configuration(
        answers={
            "lifecycle": "offline-codegen",
            "membership": "guaranteed-member",
            "key_domain": "u32-nonzero",
            "priority": "scalar-latency",
        },
        key_count=31016,
    )
    assert rec_fr.hash_function == "XorShiftMultiplyRX"
    assert rec_fr.fast_range is True
    assert rec_fr.bipartite is True
    assert "--UseFastRange" in rec_fr.snippets.c_cli


@pytest.mark.parametrize(
    "lifecycle,count,algorithm,fast_range",
    [
        ("online-jit", 4096, "Chm01", False),
        ("offline-codegen", 65_536, "Chm01", True),
        ("persistent-mmap", 262_144, "Chm01", True),
        ("gpu-device", 262_144, "Chm02", True),
        ("hardware-rtl", 4096, "Chm01", False),
    ],
)
def test_clustered_chm(
    lifecycle: str, count: int, algorithm: str, fast_range: bool
) -> None:
    rec = advise_configuration(
        answers={"lifecycle": lifecycle, "key_domain": "u32-clustered"},
        key_count=count,
    )
    assert rec.algorithm == algorithm
    assert rec.active_pipeline["ingestion"] == "native-u32"
    assert rec.active_pipeline["hash"] == rec.hash_function == "XorShiftMultiplyRX"
    assert rec.bipartite and rec.fast_range == fast_range
    flag = "--UseFastRange" if fast_range else "--UseBipartiteGraph"
    assert flag in rec.snippets.c_cli
    assert f"{algorithm} XorShiftMultiplyRX And" in rec.snippets.c_cli
    assert "--KeySizeInBytes=8" not in rec.snippets.c_cli
    assert "--hash-function XorShiftMultiplyRX" in rec.snippets.python_cli
    if lifecycle == "online-jit":
        assert rec.primary_header == "PerfectHash/PerfectHashOnlineRawdog.h"
    if lifecycle == "hardware-rtl":
        assert "XOR before one DSP multiplier per endpoint" in " ".join(rec.rationale)


@pytest.mark.parametrize("domain", ["u64-sparse", "u128-wide"])
def test_downsized_rtl_hash(domain: str) -> None:
    rec = advise_configuration(
        answers={"lifecycle": "hardware-rtl", "key_domain": domain}, key_count=4096
    )
    assert rec.bipartite and not rec.fast_range
    assert rec.hash_function == "XorShiftMultiplyRX"


@pytest.mark.parametrize("domain", ["u32-clustered", "u64-sparse", "u128-wide"])
@pytest.mark.parametrize("count", [4096, 65_536, 262_144])
def test_structured_chm_locality(domain: str, count: int) -> None:
    rec = advise_configuration(
        answers={
            "lifecycle": "offline-codegen",
            "key_domain": domain,
            "priority": "cache-locality",
            "membership": "checked-exact",
        },
        key_count=count,
    )
    assert rec.bipartite and rec.hash_function == "XorShiftMultiplyRX"
    assert rec.find_best_graph and "--FindBestGraph" in rec.snippets.c_cli
    assert rec.best_coverage_type == "HighestEndpointReadConcentration"
    assert rec.tune_best_graph == (count >= 65_536)
    assert ("--TuneBestGraph" in rec.snippets.c_cli.split()) == (count >= 65_536)
    assert ("--TuneBestGraphOrder=Random" in rec.snippets.c_cli) == (count >= 65_536)
    assert "--DisableImplicitKeyDownsizing" not in rec.snippets.c_cli
    assert ("--KeySizeInBytes=8" in rec.snippets.c_cli) == (domain == "u64-sparse")
    assert any("--FastRangeAsymmetryPreset=Auto" in n.message for n in rec.notes) == (
        count >= 262_144
    )
    if domain == "u32-clustered":
        assert rec.selected_footprint.verify_bytes == 4 * count


@pytest.mark.parametrize(
    "count,expected",
    [
        (16_383, "MultiplyShiftR"),
        (16_384, "XorShiftMultiplyRX"),
        (16_385, "XorShiftMultiplyRX"),
        (250_000, "XorShiftMultiplyRX"),
    ],
)
def test_fastrange_hash_threshold(count: int, expected: str) -> None:
    # The GPU solver selects FastRange even below the CPU layout threshold.
    rec = advise_configuration(
        answers={"lifecycle": "gpu-device", "priority": "fast-build"}, key_count=count
    )
    assert rec.algorithm == "Chm02" and rec.fast_range
    assert rec.hash_function == expected


@pytest.mark.parametrize(
    "domain,host,count,fast_range,expected",
    [
        ("u32-nonzero", "c-cpp", 16_384, False, "MultiplyShiftRX"),
        ("u32-nonzero", "c-cpp", 16_385, True, "XorShiftMultiplyRX"),
        ("u32-with-zero", "c-cpp", 16_385, True, "XorShiftMultiplyRX"),
        ("u32-nonzero", "rust", 16_385, False, "MultiplyShiftR"),
    ],
)
def test_cpu_hash_layout_boundary(
    domain: str, host: str, count: int, fast_range: bool, expected: str
) -> None:
    rec = advise_configuration(
        answers={"key_domain": domain, "host_language": host}, key_count=count
    )
    assert rec.fast_range == fast_range
    assert rec.hash_function == expected


@pytest.mark.parametrize(
    "domain", ["u32-clustered", "u64-sparse", "u128-wide", "u32-with-zero", "u64-dense"]
)
def test_zero_safe_pilot_offline_alternative(domain: str) -> None:
    rec = advise_configuration(
        answers={"key_domain": domain, "priority": "memory-footprint"},
        key_count=31_016,
    )
    assert rec.compact_pilot and rec.active_pipeline["hash"] == "pilot-mixer"
    assert "--algorithm pilot_mphf" in rec.snippets.python_cli
    assert "ph create" not in rec.snippets.python_cli
    for term in ("XorShiftMultiplyRX", "--fast-range", "--bipartite"):
        assert term not in rec.snippets.python_cli
    if domain in {"u32-with-zero", "u64-dense"}:
        assert "--UseBipartiteGraph" in rec.snippets.c_cli
    else:
        assert "Chm01 XorShiftMultiplyRX And" in rec.snippets.c_cli
        assert "--UseFastRange" in rec.snippets.c_cli


@pytest.mark.parametrize("count", [(1 << 30) + 1, 2_000_000_000, 2_000_000_001])
def test_clustered_pilot_chm_limit(count: int) -> None:
    rec = advise_configuration(
        answers={"key_domain": "u32-clustered", "priority": "memory-footprint"},
        key_count=count,
    )
    assert rec.compact_pilot
    assert ("--UseFastRange" in rec.snippets.c_cli) == (count <= 2_000_000_000)


def test_wide_pilot_and_chm_projections() -> None:
    rec = advise_configuration(
        answers={"lifecycle": "gpu-device", "key_domain": "u128-wide"}, key_count=4096
    )
    assert rec.compact_pilot
    snippets = rec.snippets
    assert "projected64.keys" in snippets.python_cli
    assert "--key-size-bytes 8" in snippets.python_cli
    assert "projected32.keys" in snippets.c_cli
    assert "--KeySizeInBytes=8" not in snippets.c_cli
    assert "Chm01 XorShiftMultiplyRX And" in snippets.c_cli
    assert "PhOnlineJitCreateTableFromDeviceKeys128Ex" in snippets.cuda_cpp
    assert "perfecthash::cuda::device_view128" in snippets.cuda_cpp
    assert "View.find128(Probes[I])" in snippets.cuda_cpp
    assert "Slot == UINT32_MAX ? UINT32_MAX : Rows[Slot]" in snippets.cuda_cpp
    assert "Opts.Flags.SlotToRowId = 1;" in snippets.cuda_cpp
    assert "Opts.Flags.OrderedKeys" not in snippets.cuda_cpp
    assert "&CreateFlags, &Table" in snippets.c_cpp
    assert "Status = PhDownsizeKeys128(" in snippets.c_cpp
    assert "if (Status == 0) {\n    Status = PhOnlineJitCreateTable64Ex(" in (
        snippets.c_cpp
    )
    assert "Status = PhOnlineJitIndex64(Table, ProjectedKeys[0], OutSlots)" in (
        snippets.c_cpp
    )


@pytest.mark.parametrize("domain", ["u32-clustered", "u64-sparse", "u128-wide"])
def test_portable_chm_uses_uncompiled_lookup(domain: str) -> None:
    rec = advise_configuration(
        answers={"key_domain": domain, "platform": "portable"}, key_count=31_016
    )
    assert "PhOnlineJitHashXorShiftMultiplyRX" in rec.snippets.c_cpp
    assert "PhOnlineJitCompileTable" not in rec.snippets.c_cpp
    assert any(note.code == "portable-no-jit" for note in rec.notes)
    assert "build_jit_table(keys, compile_jit=False" in rec.snippets.python_api
    assert 'hash_function="XorShiftMultiplyRX"' in rec.snippets.python_api
    assert "requests JIT compilation" in rec.snippets.python_cli


def test_cache_locality_objectives_select_valid_predicates() -> None:
    rec_window = advise_configuration(
        answers={
            "lifecycle": "offline-codegen",
            "priority": "cache-locality",
            "probe_pattern": "sequential-window",
        },
        key_count=31016,
    )
    assert rec_window.find_best_graph is True
    assert rec_window.best_coverage_type == "LowestWindowedEndpointCacheLines"

    rec_tiny = advise_configuration(
        answers={
            "lifecycle": "offline-codegen",
            "priority": "cache-locality",
        },
        key_count=128,
    )
    assert rec_tiny.find_best_graph is False
    assert any(n.code == "findbest-min-keys" for n in rec_tiny.notes)


@pytest.mark.parametrize("platform", ["x86_64", "arm64", "portable"])
@pytest.mark.parametrize("membership", ["guaranteed-member", "checked-exact"])
def test_wide_cpu_pilot_options(platform: str, membership: str) -> None:
    answers = {
        "key_domain": "u128-wide",
        "priority": "memory-footprint",
        "host_language": "python",
        "platform": platform,
        "membership": membership,
    }
    rec = advise_configuration(answers=answers, key_count=262_144)
    notes = {n.code: n.message for n in rec.notes}
    assert "PilotAes" in notes["pilot-aes"]
    assert "PilotTryLow64" in notes["pilot-first-projection"]
    assert "PilotTryFold" in notes["pilot-first-projection"]
    assert "chm-stream64" not in notes
    assert rec.selected_footprint.verify_bytes == 16 * rec.key_count
    c = rec.snippets.c_cpp
    py = rec.snippets.python_api
    assert "PhOnlineJitCreateTable128Ex" in c and "key_size_bytes=16" in py
    assert (
        ("CreateFlags.PilotAes = 1" in c)
        == ("pilot_aes=True" in py)
        == (platform != "portable")
    )
    assert ("compile_jit=False" in py) == (platform == "portable")
    assert ("compact_pilot=True" in py) == (platform == "portable")
    assert any("16 bytes per key" in line for line in rec.rationale)
    assert (
        ("CreateFlags.PilotTryLow64 = 1" in c)
        == ("pilot_try_low64=True" in py)
        == (platform == "portable")
    )
    if rec.checked_membership:
        assert rec.active_pipeline["verification"] == "checked-keys"
        assert "PhOnlineJitFind128Batch" in c and "table.lookup_exact_many" in py
    else:
        assert "PhOnlineJitIndex128Batch" in c and "table.index_many" in py
    compile(py, "<wide pilot>", "exec")


@pytest.mark.parametrize("domain", ["byte-strings", "string-prefixes"])
def test_string_aes_advice(domain: str) -> None:
    rec = advise_configuration(answers={"key_domain": domain})
    note = next(n.message for n in rec.notes if n.code == "string-aes")
    assert "at least 16 bytes" in note
    assert "PH_STRING_CREATE_FLAGS Flags = {0}" in note
    assert "Flags.Aes = 1" in note
    assert "PhStringCreateEx(Keys, Count, &Flags)" in note


def test_contraction_is_a_separate_first_winner_option() -> None:
    answers = {
        "key_domain": "u32-clustered",
        "platform": "cuda",
        "priority": "cache-locality",
        "lifecycle": "offline-codegen",
    }
    rec = advise_configuration(answers=answers, key_count=283_263)
    note = next(n.message for n in rec.notes if n.code == "fixed-seed1-contraction")
    assert "nonzero" in note and "first-winner Chm02 MultiplyShiftRX And" in note
    assert (
        "--UseFixedSeed1Contraction" in note and "--use-fixed-seed1-contraction" in note
    )
    assert rec.fast_range and rec.find_best_graph
    assert "--UseFixedSeed1Contraction" not in rec.snippets.c_cli
    assert "--use-fixed-seed1-contraction" not in rec.snippets.python_cli
    for patch, count in (
        ({"platform": "arm64"}, 283_263),
        ({"lifecycle": "online-jit"}, 283_263),
        ({"key_domain": "u32-with-zero"}, 283_263),
        ({}, (1 << 30) + 1),
    ):
        other = advise_configuration(answers={**answers, **patch}, key_count=count)
        assert all(n.code != "fixed-seed1-contraction" for n in other.notes)


@pytest.mark.parametrize("count", [262_143, 262_144])
def test_large_cpu_table_notes(count: int) -> None:
    rec = advise_configuration(key_count=count)
    notes = {n.code: n.message for n in rec.notes}
    if count < 262_144:
        assert "x3d-affinity" not in notes and "chm-stream64" not in notes
    else:
        assert "query_recommended_cpu_affinity" in notes["x3d-affinity"]
        assert "PhOnlineJitQueryRecommendedCpuAffinityForSize" in notes["x3d-affinity"]
        assert "PhOnlineJitIndex32BatchStreaming" in notes["chm-stream64"]
        assert "unequal banks" in notes["chm-stream64"]
    for domain in ("u32-nonzero", "u128-wide", "byte-strings", "string-prefixes"):
        gpu = advise_configuration(
            answers={"host_language": "cuda-cpp", "key_domain": domain},
            key_count=count,
        )
        cpu_only = {
            "x3d-affinity",
            "chm-stream64",
            "pilot-aes",
            "pilot-first-projection",
            "string-aes",
        }
        assert cpu_only.isdisjoint(n.code for n in gpu.notes)


@pytest.mark.parametrize("domain", ["byte-strings", "string-prefixes"])
def test_string_chm_comparisons(domain: str) -> None:
    rec = advise_configuration(answers={"key_domain": domain}, key_count=(1 << 30) + 1)
    assert "PerfectHashCreate" not in rec.snippets.c_cli
    assert "PhString.h" in rec.snippets.c_cli
    assert "examples/string-prefix-perfecthash/README.md" in rec.snippets.c_cli
    layouts = {fp.id for fp in rec.footprints}
    assert "string-layered" in layouts
    assert "chm-and" not in layouts
    assert "chm-fastrange" in layouts


def test_string_and_gpu_join_paths() -> None:
    rec_prefix = advise_configuration(preset="llm-bpe-tokenizer")
    assert rec_prefix.algorithm == "PhPrefix"
    assert "PhPrefixLongest" in rec_prefix.snippets.c_cpp
    assert '{"alphabet", 8}' in rec_prefix.snippets.c_cpp
    assert "PhString SDK" in rec_prefix.snippets.python_cli
    assert "PhString.h" in rec_prefix.snippets.python_api

    rec_exact_str = advise_configuration(
        answers={"key_domain": "byte-strings", "membership": "checked-exact"},
        key_count=4096,
    )
    assert rec_exact_str.algorithm == "PhString"
    assert 'PhStringFind(Table, (PH_STRING_VIEW){"alpha", 5})' in (
        rec_exact_str.snippets.c_cpp
    )

    rec_mmap_cuda = advise_configuration(
        answers={
            "lifecycle": "persistent-mmap",
            "platform": "cuda",
            "key_domain": "u64-dense",
        },
        key_count=500_000,
    )
    assert rec_mmap_cuda.active_pipeline["runtime"] == "mmap-view"
    assert "examples/persistent-columnar-and-elf" in rec_mmap_cuda.relevant_examples

    rec_wide = advise_configuration(preset="ipv6-xdp-routing")
    assert "PhDownsizeKeys128" in rec_wide.snippets.python_cli
    assert "PhDownsizeKeys128" in rec_wide.snippets.python_api
    assert "CreateFlags.FastRange = 1;" in rec_wide.snippets.c_cpp

    rec_wide_small = advise_configuration(
        answers={
            "lifecycle": "offline-codegen",
            "membership": "guaranteed-member",
            "key_domain": "u128-wide",
        },
        key_count=300,
    )
    assert rec_wide_small.bipartite is True
    assert rec_wide_small.fast_range is False
    assert "CreateFlags.Bipartite = 1;" in rec_wide_small.snippets.c_cpp
    assert "CreateFlags.FastRange" not in rec_wide_small.snippets.c_cpp

    rec_chm02 = advise_configuration(
        answers={
            "lifecycle": "online-jit",
            "platform": "cuda",
            "key_domain": "u32-with-zero",
            "priority": "fast-build",
        },
        key_count=31016,
    )
    assert rec_chm02.algorithm == "Chm02"
    assert "GPU Chm02 solving" in rec_chm02.snippets.python_cli
    assert "CreateFlags.CudaSolve" in rec_chm02.snippets.python_api

    rec_gpu = advise_configuration(preset="gpu-columnar-join")
    assert rec_gpu.algorithm == "CompactPilot"
    assert rec_gpu.use_cuda is True
    assert "PhOnlineJitCreateTableFromDeviceKeys64Ex" in rec_gpu.snippets.cuda_cpp


@pytest.mark.skipif(not HAS_REPO_TREE, reason="Requires full git repository checkout.")
def test_build_docs_rejects_unsafe_output_paths(tmp_path: Path) -> None:
    proc_repo = subprocess.run(
        [
            sys.executable,
            "-m",
            "perfecthash",
            "docs",
            "build",
            "--output",
            str(REPO_ROOT / "docs" / "guide"),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "python")},
    )
    assert proc_repo.returncode != 0
    assert "Refusing" in proc_repo.stderr

    unrelated = tmp_path / "nonempty"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("do not delete", encoding="utf-8")
    proc_nonempty = subprocess.run(
        [
            sys.executable,
            "-m",
            "perfecthash",
            "docs",
            "build",
            "--output",
            str(unrelated),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "python")},
    )
    assert proc_nonempty.returncode != 0
    assert "Refusing" in proc_nonempty.stderr
    assert (unrelated / "keep.txt").is_file()


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown preset"):
        advise_configuration(preset="does-not-exist")
    with pytest.raises(ValueError, match="Invalid value"):
        advise_configuration(answers={"lifecycle": "quantum-teleport"})
    with pytest.raises(ValueError, match="key_count must be between"):
        advise_configuration(key_count=0)
    with pytest.raises(ValueError, match="key_count must be between"):
        advise_configuration(key_count=5_000_000_000)


@pytest.mark.skipif(not HAS_REPO_TREE, reason="Requires full git repository checkout.")
def test_committed_advisor_js_catalog_is_in_sync() -> None:
    raw = json.loads(
        (REPO_ROOT / "python" / "perfecthash" / "advisor_data.json").read_text(
            encoding="utf-8"
        )
    )
    expected = (
        "// Auto-generated from advisor_data.json by perfecthash.docs.site.\n"
        "// Run `ph docs sync` after updates.\n"
        f"globalThis.PERFECTHASH_ADVISOR_CATALOG = {json.dumps(raw, indent=2)};\n"
    )
    actual = (REPO_ROOT / "docs" / "guide" / "assets" / "advisor-data.js").read_text(
        encoding="utf-8"
    )
    assert actual == expected


def test_cli_advise_json_and_schema() -> None:
    res_schema = RUNNER.invoke(app, ["advise", "--schema"])
    assert res_schema.exit_code == 0
    schema_obj = json.loads(res_schema.stdout)
    assert schema_obj["schema_version"] == "1.1.0"
    for term in (
        "u32-clustered",
        "--TuneBestGraph",
        "HighestEndpointReadConcentration",
        "LowestWindowedEndpointPages",
        "--FastRangeAsymmetryPreset=Auto",
    ):
        assert term in res_schema.stdout

    res_clustered = RUNNER.invoke(
        app, ["advise", "--key-domain", "u32-clustered", "--format", "json"]
    )
    assert res_clustered.exit_code == 0
    expected = advise_configuration(answers={"key_domain": "u32-clustered"})
    assert json.loads(res_clustered.stdout) == expected.model_dump()

    res_presets = RUNNER.invoke(app, ["advise", "--list-presets", "--format", "json"])
    assert res_presets.exit_code == 0
    presets_obj = json.loads(res_presets.stdout)
    assert len(presets_obj) >= 12

    res_rec = RUNNER.invoke(
        app,
        [
            "advise",
            "--preset",
            "hpc-kmer-sparse",
            "--key-count",
            "5000000",
            "--format",
            "json",
        ],
    )
    assert res_rec.exit_code == 0
    rec_obj = json.loads(res_rec.stdout)
    assert rec_obj["algorithm"] == "CompactPilot"
    assert rec_obj["key_count"] == 5000000

    res_md = RUNNER.invoke(app, ["advise", "--preset", "compiler-keywords"])
    assert res_md.exit_code == 0
    assert "## Selected Pipeline" in res_md.stdout


def test_workload_fit_exit_ramps_and_cautions() -> None:
    catalog = load_advisor_catalog()
    rec_clean = advise_configuration(preset="compiler-keywords")
    assert rec_clean.fit_verdict == "recommended"
    assert rec_clean.better_alternatives == []

    for fit_key, rule in catalog.exit_ramps.items():
        rec_exit = advise_configuration(answers={"workload_fit": fit_key})
        assert rec_exit.fit_verdict == "prefer-alternative"
        assert len(rec_exit.better_alternatives) == 1
        assert rec_exit.better_alternatives[0].name == rule.alternative_name
        assert rec_exit.relevant_docs[0] == "user-guide/when-to-use/"
        assert any(n.code == f"exit-ramp-{fit_key}" for n in rec_exit.notes)

    rec_gpu = advise_configuration(preset="gpu-columnar-join")
    assert rec_gpu.fit_verdict == "caution"
    assert "user-guide/when-to-use/" in rec_gpu.relevant_docs
    assert any("cuco::static_map" in a.name for a in rec_gpu.better_alternatives)

    rec_kmer = advise_configuration(preset="hpc-kmer-sparse")
    assert rec_kmer.fit_verdict == "caution"
    assert any("SSHash" in a.name for a in rec_kmer.better_alternatives)

    res_cli = RUNNER.invoke(
        app, ["advise", "--workload-fit", "mutable-dynamic", "--format", "markdown"]
    )
    assert res_cli.exit_code == 0
    assert "Candid Fit Assessment: Prefer SOTA Alternative" in res_cli.stdout


@pytest.mark.skipif(not HAS_REPO_TREE, reason="Requires full git repository checkout.")
def test_javascript_engine_matches_python_engine() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not available for JS advisor parity check.")

    js_engine = REPO_ROOT / "docs" / "guide" / "assets" / "ph-advisor.js"
    catalog_json = REPO_ROOT / "python" / "perfecthash" / "advisor_data.json"
    assert js_engine.is_file()

    catalog = load_advisor_catalog()
    preset_cases: list[dict[str, object]] = [{"preset": p.id} for p in catalog.presets]
    extra_cases: list[dict[str, object]] = [
        *[
            {"answers": {"key_domain": domain}, "key_count": (1 << 30) + 1}
            for domain in ("byte-strings", "string-prefixes")
        ],
        {
            "answers": {"lifecycle": "online-jit", "priority": "memory-footprint"},
            "key_count": 2_000_000_001,
        },
        {
            "answers": {"lifecycle": "persistent-mmap", "host_language": "rust"},
            "key_count": 2_000_000_000,
        },
        *[
            {
                "answers": {
                    "lifecycle": "persistent-mmap",
                    "key_domain": "u64-dense",
                    "membership": membership,
                },
                "key_count": count,
            }
            for membership in ("guaranteed-member", "checked-exact")
            for count in (34, 4096, 294_900, 500_000, 4_294_967_295)
        ],
        *[
            {
                "answers": {"lifecycle": "offline-codegen", "key_domain": "u64-dense"},
                "key_count": count,
            }
            for count in (
                4,
                8,
                23,
                128,
                129,
                32_767,
                32_768,
                65_536,
                65_537,
                2_000_000_000,
            )
        ],
        *[
            {
                "answers": {
                    "lifecycle": "offline-codegen",
                    "key_domain": "u32-nonzero",
                    "priority": "scalar-latency",
                    "host_language": host,
                    "platform": platform,
                },
                "key_count": 32_768,
            }
            for host, platform in (
                ("rust", "portable"),
                ("cuda-cpp", "portable"),
                ("c-cpp", "cuda"),
            )
        ],
        {
            "answers": {
                "lifecycle": "offline-codegen",
                "key_domain": "u64-sparse",
                "host_language": "rust",
            },
            "key_count": (1 << 30) + 1,
        },
        {
            "answers": {"lifecycle": "offline-codegen", "key_domain": "u64-sparse"},
            "key_count": 4096,
        },
        {
            "answers": {
                "lifecycle": "offline-codegen",
                "key_domain": "u64-dense",
                "priority": "cache-locality",
            },
            "key_count": 512,
        },
        *[
            {
                "answers": {
                    "lifecycle": "offline-codegen",
                    "key_domain": "u64-dense",
                    "membership": membership,
                    "probe_pattern": "vector-batch",
                },
                "key_count": count,
            }
            for count, membership in (
                (4096, "guaranteed-member"),
                (500_000, "checked-exact"),
            )
        ],
        {
            "answers": {
                "host_language": "python",
                "platform": "portable",
                "lifecycle": "offline-codegen",
                "membership": "checked-exact",
                "probe_pattern": "vector-batch",
                "key_domain": "u64-dense",
            },
            "key_count": 75000,
        },
        {
            "preset": "persistent-columnar-elf",
            "answers": {"host_language": "python"},
            "key_count": 75000,
        },
        {
            "answers": {
                "host_language": "python",
                "probe_pattern": "vector-batch",
                "membership": "checked-exact",
                "key_domain": "u64-sparse",
                "lifecycle": "online-jit",
            },
            "key_count": 2500,
        },
        {
            "answers": {
                "lifecycle": "offline-codegen",
                "membership": "guaranteed-member",
                "key_domain": "u32-nonzero",
                "priority": "cache-locality",
                "probe_pattern": "single-random",
            },
            "key_count": 8192,
        },
        {
            "answers": {
                "lifecycle": "hardware-rtl",
                "membership": "checked-exact",
                "key_domain": "u128-wide",
            },
            "key_count": 4096,
        },
        {
            "answers": {
                "lifecycle": "online-jit",
                "platform": "portable",
                "key_domain": "u32-with-zero",
            },
            "key_count": 2048,
        },
        {
            "answers": {
                "lifecycle": "offline-codegen",
                "membership": "checked-exact",
                "key_domain": "u32-nonzero",
            },
            "key_count": 160,
        },
        {
            "answers": {
                "lifecycle": "offline-codegen",
                "membership": "guaranteed-member",
                "key_domain": "u128-wide",
            },
            "key_count": 300,
        },
        {
            "answers": {
                "lifecycle": "persistent-mmap",
                "platform": "cuda",
                "key_domain": "u64-dense",
            },
            "key_count": 500_000,
        },
        {
            "answers": {
                "key_domain": "byte-strings",
                "membership": "checked-exact",
            },
            "key_count": 4096,
        },
        *[
            {"answers": {"workload_fit": wf}, "key_count": 65536}
            for wf in [
                "mutable-dynamic",
                "dense-contiguous",
                "ephemeral-oneshot",
                "boolean-filter-only",
                "cidr-hierarchical-lpm",
                "spatial-3d-grid",
                "range-ordered-scan",
            ]
        ],
        {
            "answers": {
                "lifecycle": "online-jit",
                "membership": "checked-exact",
                "key_domain": "u32-nonzero",
                "probe_pattern": "single-random",
            },
            "key_count": 65536,
        },
        {
            "answers": {"lifecycle": "offline-codegen", "priority": "cache-locality"},
            "key_count": 1_500_000_000,
        },
    ]
    choices = {q.id: [c.value for c in q.choices] for q in catalog.questions}
    locality_cases: list[dict[str, object]] = [
        {
            "answers": {
                "priority": "cache-locality",
                "lifecycle": lifecycle,
                "key_domain": domain,
                "probe_pattern": pattern,
                "platform": platform,
            },
            "key_count": count,
        }
        for lifecycle in choices["lifecycle"]
        for domain in choices["key_domain"]
        for pattern in choices["probe_pattern"]
        for platform in choices["platform"]
        for count in (511, 512, 65_535, 65_536, 262_143, 262_144)
    ]
    cases = preset_cases + extra_cases + locality_cases

    def add_cases(*counts: int, **answers: str) -> None:
        cases.extend({"answers": answers, "key_count": n} for n in counts)

    for platform in choices["platform"]:
        for membership in choices["membership"]:
            add_cases(
                262_143,
                262_144,
                key_domain="u128-wide",
                priority="memory-footprint",
                host_language="python",
                platform=platform,
                membership=membership,
            )
    add_cases(
        283_263,
        (1 << 30) + 1,
        key_domain="u32-clustered",
        lifecycle="offline-codegen",
        platform="cuda",
        priority="scalar-latency",
    )
    cases.append({"answers": {"key_domain": "u32-clustered"}})
    add_cases(
        (1 << 30) + 1,
        2_000_000_000,
        2_000_000_001,
        key_domain="u32-clustered",
        priority="memory-footprint",
    )
    add_cases(31_016, key_domain="u64-dense", priority="memory-footprint")
    for domain in ("u32-clustered", "u64-sparse", "u128-wide"):
        add_cases(31_016, key_domain=domain, platform="portable")
    add_cases(
        16_383, 16_384, 16_385, 250_000, lifecycle="gpu-device", priority="fast-build"
    )
    for domain in ("u32-nonzero", "u32-with-zero"):
        for host in ("c-cpp", "rust"):
            add_cases(16_384, 16_385, key_domain=domain, host_language=host)
    for lifecycle in ("online-jit", "offline-codegen"):
        add_cases(
            4096,
            lifecycle=lifecycle,
            key_domain="u32-nonzero",
            host_language="rust",
            priority="scalar-latency",
        )
        add_cases(
            2500,
            lifecycle=lifecycle,
            key_domain="u32-clustered",
            membership="checked-exact",
            host_language="python",
            priority="scalar-latency",
            probe_pattern="vector-batch",
        )
    for domain in ("u32-clustered", "u64-sparse", "u128-wide", "u32-with-zero"):
        add_cases(31_016, key_domain=domain, priority="memory-footprint")
        for lifecycle in choices["lifecycle"]:
            for options in (
                {},
                {"priority": "memory-footprint"},
                {"priority": "cache-locality", "membership": "checked-exact"},
            ):
                add_cases(
                    4096,
                    31_016,
                    65_536,
                    262_144,
                    lifecycle=lifecycle,
                    key_domain=domain,
                    **options,
                )
    for host in choices["host_language"]:
        for priority in ("cache-locality", "batch-throughput"):
            cases.append(
                {
                    "answers": {
                        "lifecycle": "offline-codegen",
                        "host_language": host,
                        "priority": priority,
                    },
                    "key_count": 262_144,
                }
            )

    cat_str = json.dumps(str(catalog_json))
    eng_str = json.dumps(str(js_engine))
    node_script = (
        "const fs = require('fs');\n"
        f"const cat = JSON.parse(fs.readFileSync({cat_str}, 'utf8'));\n"
        f"const adv = require({eng_str});\n"
        "adv.setCatalog(cat);\n"
        "const cases = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const assert = require('assert');\n"
        "for (const key_domain of ['u64-dense', 'u64-sparse', 'u32-nonzero']) {\n"
        "  const answers = {lifecycle: 'offline-codegen', platform: 'portable', "
        "key_domain};\n"
        "  assert.throws(() => adv.recommend({answers, key_count:2000000001}),\n"
        "                /2,000,000,000/);\n"
        "}\n"
        "for (const lifecycle of ['online-jit', 'persistent-mmap', 'gpu-device']) {\n"
        "  assert.throws(() => adv.recommend({answers: {lifecycle}, "
        "key_count: 2000000001}), /2,000,000,000/);\n"
        "}\n"
        "assert.throws(() => adv.recommend({answers: {lifecycle: 'hardware-rtl'}, "
        "key_count: 1073741825}), /1,073,741,824/);\n"
        "const out = cases.map((c) => adv.recommend(c));\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        [node, "-e", node_script],
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        check=True,
    )
    js_results = json.loads(proc.stdout)
    assert len(js_results) == len(cases)

    for idx, case in enumerate(cases):
        py_rec = advise_configuration(
            preset=case.get("preset"),  # type: ignore[arg-type]
            answers=case.get("answers"),  # type: ignore[arg-type]
            key_count=case.get("key_count"),  # type: ignore[arg-type]
        ).model_dump()
        assert js_results[idx] == py_rec, f"JS/Python mismatch on case {idx}: {case}"
