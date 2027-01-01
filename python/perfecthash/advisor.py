# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Recommend a PerfectHash configuration for a described workload."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import TuneOrder

AdvisorQuestionId = Literal[
    "workload_fit",
    "lifecycle",
    "membership",
    "key_domain",
    "key_count_band",
    "priority",
    "platform",
    "probe_pattern",
    "host_language",
]

QUESTION_ORDER: tuple[AdvisorQuestionId, ...] = (
    "workload_fit",
    "lifecycle",
    "membership",
    "key_domain",
    "key_count_band",
    "priority",
    "platform",
    "probe_pattern",
    "host_language",
)

FitVerdict = Literal["recommended", "caution", "prefer-alternative"]

# PerfectHashKeys.h limits the input before CHM graph sizing.
_MAXIMUM_CHM_KEYS = 2_000_000_000
# And doubles the next power of two into a uint32 vertex count.
_MAXIMUM_AND_KEYS = 1 << 30
_CLUSTERED_OR_DOWNSIZED = {"u32-clustered", "u64-sparse", "u128-wide"}


class PipelineNode(BaseModel):
    """One selectable component within a pipeline stage."""

    model_config = ConfigDict(frozen=True)

    id: str
    label: str
    tag: str


class PipelineStage(BaseModel):
    """One stage of the build and lookup pipeline, with its components."""

    model_config = ConfigDict(frozen=True)

    id: str
    label: str
    nodes: list[PipelineNode]


class AdvisorChoice(BaseModel):
    """One accepted answer to an advisor question."""

    model_config = ConfigDict(frozen=True)

    value: str
    label: str
    tag: str
    summary: str
    default_count: int | None = None


class AdvisorQuestion(BaseModel):
    """One workload question, its default answer and its accepted choices.

    Use ``id`` as the key and a choice's ``value`` as the value in the
    ``answers`` argument of :func:`advise_configuration`.
    """

    model_config = ConfigDict(frozen=True)

    id: AdvisorQuestionId
    step: int
    title: str
    prompt: str
    default: str
    choices: list[AdvisorChoice]


class AdvisorPreset(BaseModel):
    """A named workload with a key count and prefilled answers."""

    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    category: str
    summary: str
    example_path: str
    doc_path: str
    key_count: int
    answers: dict[AdvisorQuestionId, str]


class ExitRampRule(BaseModel):
    """Rule that sends a ``workload_fit`` answer to another data structure.

    The catalog stores these rules by answer. A match sets the verdict to
    ``prefer-alternative``.
    """

    model_config = ConfigDict(frozen=True)

    headline_prefix: str
    alternative_name: str
    when_to_prefer: str
    reason: str


class AlternativeApproach(BaseModel):
    """Another data structure and the workload that favors it."""

    model_config = ConfigDict(frozen=True)

    name: str
    when_to_prefer: str
    reason: str


class AdvisorCatalog(BaseModel):
    """Questions, presets and routing rules used by the advisor."""

    model_config = ConfigDict(frozen=True)

    schema_version: str
    title: str
    summary: str
    pipeline_stages: list[PipelineStage]
    exit_ramps: dict[str, ExitRampRule] = Field(default_factory=dict)
    caution_rules: dict[str, AlternativeApproach] = Field(default_factory=dict)
    questions: list[AdvisorQuestion]
    presets: list[AdvisorPreset]


class FootprintVariant(BaseModel):
    """Estimated memory use of one table layout.

    ``index_bytes`` covers the index and ``verify_bytes`` covers stored keys.
    ``selected`` marks the recommended layout.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    label: str
    index_bytes: int
    verify_bytes: int
    total_bytes: int
    index_bits_per_key: float
    total_bits_per_key: float
    cache_tier: str
    selected: bool


class AdvisorNote(BaseModel):
    """An informational message or warning with a stable ``code``."""

    model_config = ConfigDict(frozen=True)

    severity: Literal["info", "warning"]
    code: str
    message: str


class AdvisorSnippets(BaseModel):
    """Generated commands and source snippets for a recommendation."""

    model_config = ConfigDict(frozen=True)

    c_cli: str
    python_cli: str
    cmake: str
    c_cpp: str
    python_api: str
    cuda_cpp: str


class AdvisorRecommendation(BaseModel):
    """A complete recommendation with its rationale, sizes and snippets.

    Check ``fit_verdict`` before using the configuration. For
    ``prefer-alternative``, ``better_alternatives`` names a better match and
    the remaining fields describe a fallback. ``next_questions`` lists the
    answers that came from defaults. Serialize with ``model_dump_json()``.
    """

    model_config = ConfigDict(frozen=True)

    schema_version: str
    preset_id: str | None = None
    fit_verdict: FitVerdict = "recommended"
    better_alternatives: list[AlternativeApproach] = Field(default_factory=list)
    headline: str
    summary: str
    answers: dict[AdvisorQuestionId, str]
    answered_questions: list[AdvisorQuestionId]
    next_questions: list[AdvisorQuestionId]
    key_count: int
    algorithm: str
    layout: str
    hash_function: str
    mask_function: str
    bipartite: bool
    fast_range: bool
    compact_pilot: bool
    checked_membership: bool
    find_best_graph: bool
    best_coverage_type: str | None = None
    tune_best_graph: bool = False
    tune_best_graph_order: TuneOrder | None = None
    cmake_build_profile: str
    use_cuda: bool
    primary_header: str
    active_pipeline: dict[str, str]
    rationale: list[str]
    notes: list[AdvisorNote] = Field(default_factory=list)
    footprints: list[FootprintVariant]
    selected_footprint: FootprintVariant
    relevant_docs: list[str]
    relevant_examples: list[str]
    snippets: AdvisorSnippets


def _catalog_path() -> Path:
    return Path(__file__).with_name("advisor_data.json")


@lru_cache(maxsize=1)
def load_advisor_catalog() -> AdvisorCatalog:
    """Return the packaged advisor catalog.

    The result is cached for the process. Treat its lists and dictionaries as
    read-only.
    """
    raw = json.loads(_catalog_path().read_text(encoding="utf-8"))
    return AdvisorCatalog.model_validate(raw)


def load_advisor_raw_dict() -> dict[str, Any]:
    """Return a new dictionary parsed from the packaged catalog JSON."""
    data: dict[str, Any] = json.loads(_catalog_path().read_text(encoding="utf-8"))
    return data


def _round2(value: float) -> float:
    return math.floor(value * 100.0 + 0.5) / 100.0


def _next_power_of_two(value: int) -> int:
    n = max(8, value)
    return 1 << (n - 1).bit_length()


def _fastrange_vertices(key_count: int) -> int:
    # Match PhChm01InitializeFastRangeBanks across 16- and 32-bit banks.
    assigned16 = key_count <= 65536
    half = max(16, 16 * math.ceil((key_count + math.ceil(key_count / 20) + 8) / 16))
    page = 2048 if assigned16 else 1024
    target = 1056 if assigned16 else 528
    if half > 8 * page:
        half += (target - half) & (page - 1)
    return 2 * half


def _classify_cache_tier(total_bytes: int, *, is_cuda: bool) -> str:
    if total_bytes <= 48 * 1024:
        return "GPU SMEM / L1 (<48 KiB)" if is_cuda else "CPU L1 (<48 KiB)"
    if is_cuda and total_bytes <= 160 * 1024:
        return "GPU Extended SMEM (<=160 KiB)"
    if total_bytes <= 1024 * 1024:
        return "GPU L2 (<1 MiB)" if is_cuda else "CPU L2 (<=1 MiB)"
    if total_bytes <= 32 * 1024 * 1024:
        return "GPU L2 (<=32 MiB)" if is_cuda else "CPU L3 (<=32 MiB)"
    return "GPU HBM (>32 MiB)" if is_cuda else "Main DRAM (>32 MiB)"


def _key_verify_width(key_domain: str) -> int:
    if key_domain in {"u32-nonzero", "u32-with-zero", "u32-clustered"}:
        return 4
    if key_domain in {"u64-sparse", "u64-dense"}:
        return 8
    return 16


def _dictionary_sizes(n: int) -> tuple[int, int]:
    """Return packed MPHF and complete mapped image sizes in bytes."""
    # Mirror PhPilotComputeNumParts and PhPilotComputeDimensions.
    if n < 64:
        packed = n + 4 * 8
    elif n < 262_144:
        packed = math.ceil(10 * n / 36) + 4 * max(2, math.ceil(n / 99))
    else:
        parts = n // 98_304
        if parts >= 64:
            parts = 64 * math.ceil(n / (2 * 98_304 * 64))
        pilots = parts * math.ceil(100 * n / (364 * parts))
        slots = 64 * parts * math.ceil(1000 * n / (986 * 64 * parts))
        packed = pilots + 4 * (slots - n)

    # persistent::Layout aligns both arrays after the header and MPHF.
    keys = 64 * math.ceil((64 + packed) / 64)
    rows = 64 * math.ceil((keys + 8 * n) / 64)
    return packed, 4096 * math.ceil((rows + 4 * n) / 4096)


def _compute_footprints(
    *,
    key_count: int,
    key_domain: str,
    checked: bool,
    selected_id: str,
    is_cuda: bool,
    python_table: bool,
    generated_c: bool,
    dictionary_export: bool,
    and_overflow: bool,
) -> list[FootprintVariant]:
    n = max(1, key_count)
    verify_elem = _key_verify_width(key_domain) if checked else 0
    if python_table:
        # Python packs each original key with its slot and alignment padding.
        verify_elem *= 2
    verify_bytes = n * verify_elem

    edges = _next_power_of_two(n)
    if generated_c:
        # Generated C uses GetContainingType on the initial edge count.
        and_elem = 1 if edges <= 128 else 2 if edges <= 65_536 else 4
    else:
        and_elem = 2 if n <= 32_767 else 4
    and_index_bytes = 2 * edges * and_elem

    fr_vertices = _fastrange_vertices(n)
    fr_elem = 2 if n <= 65536 else 4
    fr_index_bytes = fr_vertices * fr_elem

    pilot_index_bytes = max(64, math.ceil(n * 2.68 / 8.0))
    string_index_bytes = max(128, math.ceil(n * 6.0))

    raw_variants = []
    if not and_overflow:
        label = "CHM Power-of-Two (And)"
        if generated_c:
            label += " · generated C"
        raw_variants.append(("chm-and", label, and_index_bytes))
    if n <= _MAXIMUM_CHM_KEYS:
        raw_variants.append(
            ("chm-fastrange", "CHM Bipartite FastRange (~2.10N)", fr_index_bytes)
        )
    raw_variants.append(
        ("compact-pilot", "CompactPilot MPHF (~2.68 bits/key)", pilot_index_bytes)
    )
    if selected_id == "string-layered":
        raw_variants.append(
            (
                "string-layered",
                "PhString / PhPrefix Layered Index",
                string_index_bytes,
            )
        )

    is_str_domain = key_domain in {"byte-strings", "string-prefixes"}
    variants: list[FootprintVariant] = []
    for variant_id, label, idx_bytes in raw_variants:
        v_bytes = (
            n * 24
            if (variant_id == "string-layered" and is_str_domain)
            else verify_bytes
        )
        if dictionary_export and variant_id == "compact-pilot":
            label = "CompactPilot dictionary"
            idx_bytes, tot_bytes = _dictionary_sizes(n)
            v_bytes = 12 * n
        else:
            tot_bytes = idx_bytes + v_bytes
        is_sel = variant_id == selected_id or (
            selected_id == "chm-bipartite" and variant_id == "chm-and"
        )
        variants.append(
            FootprintVariant(
                id=variant_id,
                label=label,
                index_bytes=idx_bytes,
                verify_bytes=v_bytes,
                total_bytes=tot_bytes,
                index_bits_per_key=_round2((idx_bytes * 8.0) / n),
                total_bits_per_key=_round2((tot_bytes * 8.0) / n),
                cache_tier=_classify_cache_tier(tot_bytes, is_cuda=is_cuda),
                selected=is_sel,
            )
        )
    return variants


def _band_for_count(key_count: int) -> str:
    if key_count <= 512:
        return "tiny"
    if key_count <= 65536:
        return "small"
    if key_count <= 2_000_000:
        return "medium"
    return "large"


def _native_c_files(hash_function: str) -> tuple[str, str, str]:
    table = f"input64_Chm01_{hash_function}_And"
    directory = f"out/{table}_Native64"
    return table, directory, f"{directory}/{table}_Unity.c"


def advise_configuration(
    *,
    preset: str | None = None,
    answers: dict[str, str] | None = None,
    key_count: int | None = None,
) -> AdvisorRecommendation:
    """Recommend a table configuration for a workload.

    Explicit ``answers`` override the preset. Catalog defaults fill the rest.

    Args:
        preset: Preset ID from :func:`load_advisor_catalog`.
        answers: Question IDs mapped to choice values.
        key_count: Expected number of distinct keys, from 1 to 4,294,967,295.
            Also selects ``key_count_band`` unless ``answers`` supplies it.

    Raises:
        ValueError: A name, answer or count is invalid, or the count exceeds
            the limit of the selected CHM layout.
    """
    catalog = load_advisor_catalog()
    questions_by_id = {q.id: q for q in catalog.questions}
    presets_by_id = {p.id: p for p in catalog.presets}

    selected_preset: AdvisorPreset | None = None
    if preset is not None:
        if preset not in presets_by_id:
            valid_presets = ", ".join(sorted(presets_by_id))
            msg = f"Unknown preset '{preset}'. Valid presets: {valid_presets}"
            raise ValueError(msg)
        selected_preset = presets_by_id[preset]

    provided = dict(answers or {})
    for q_key, q_val in provided.items():
        if q_key not in questions_by_id:
            raise ValueError(f"Unknown advisor question '{q_key}'.")
        question_obj = questions_by_id[q_key]  # type: ignore[index]
        valid_values = {c.value for c in question_obj.choices}
        if q_val not in valid_values:
            opts = ", ".join(sorted(valid_values))
            msg = f"Invalid value '{q_val}' for '{q_key}'. Valid values: {opts}"
            raise ValueError(msg)

    resolved: dict[AdvisorQuestionId, str] = {}
    answered: list[AdvisorQuestionId] = []
    unanswered: list[AdvisorQuestionId] = []

    for q_id in QUESTION_ORDER:
        if q_id in provided:
            resolved[q_id] = provided[q_id]
            answered.append(q_id)
        elif selected_preset is not None and q_id in selected_preset.answers:
            resolved[q_id] = selected_preset.answers[q_id]
            answered.append(q_id)
        else:
            resolved[q_id] = questions_by_id[q_id].default
            unanswered.append(q_id)

    if key_count is not None:
        if key_count < 1 or key_count > 4_294_967_295:
            raise ValueError("key_count must be between 1 and 4,294,967,295")
        effective_count = key_count
        if "key_count_band" not in provided:
            resolved["key_count_band"] = _band_for_count(effective_count)
            if "key_count_band" in unanswered:
                unanswered.remove("key_count_band")
                answered = [q for q in QUESTION_ORDER if q not in unanswered]
    elif selected_preset is not None and "key_count_band" not in provided:
        effective_count = selected_preset.key_count
    else:
        band_choice = next(
            c
            for c in questions_by_id["key_count_band"].choices
            if c.value == resolved["key_count_band"]
        )
        effective_count = band_choice.default_count or 31016

    workload_fit = resolved["workload_fit"]
    lifecycle = resolved["lifecycle"]
    membership = resolved["membership"]
    key_domain = resolved["key_domain"]
    priority = resolved["priority"]
    platform = resolved["platform"]
    probe_pattern = resolved["probe_pattern"]
    host_language = resolved["host_language"]

    is_cuda = (
        platform == "cuda" or lifecycle == "gpu-device" or host_language == "cuda-cpp"
    )
    is_string = key_domain in {"byte-strings", "string-prefixes"}
    structured_keys = key_domain in _CLUSTERED_OR_DOWNSIZED
    needs_zero_safe = key_domain != "u32-nonzero"
    and_overflow = effective_count > _MAXIMUM_AND_KEYS
    dictionary_export = lifecycle == "persistent-mmap" and key_domain == "u64-dense"
    offline_dense = lifecycle == "offline-codegen" and key_domain == "u64-dense"
    requested_check = membership == "checked-exact" or is_string
    checked = requested_check or dictionary_export

    notes: list[AdvisorNote] = []
    rationale: list[str] = []
    docs: list[str] = ["advisor/"]
    examples: list[str] = []

    if key_domain == "u128-wide" and membership == "guaranteed-member":
        notes.append(
            AdvisorNote(
                severity="info",
                code="wide-projection-verify",
                message=(
                    "Unchecked 128-bit projections assume every queried key "
                    "belongs to the build set; select Exact Membership "
                    "whenever non-members or aliases can arrive."
                ),
            )
        )

    if is_string and membership == "guaranteed-member":
        notes.append(
            AdvisorNote(
                severity="info",
                code="string-always-exact",
                message=(
                    "PhString and PhPrefix store unpadded byte spans and "
                    "always verify exact string/prefix membership (returning "
                    "PH_STRING_MISS on misses)."
                ),
            )
        )

    bipartite = False
    fast_range = False
    compact_pilot = False
    best_coverage_type: str | None = None
    tune_order: TuneOrder | None = None
    mask_function = "And"
    use_cuda_build = is_cuda
    cmake_profile = "online-rawdog-jit"
    primary_header = "PerfectHash/PerfectHashOnlineJit.h"

    if is_string:
        ingestion_id = "string-span"
    elif key_domain == "u128-wide":
        ingestion_id = "downsize-128"
    elif key_domain == "u64-dense":
        ingestion_id = "native-u64"
    elif key_domain == "u64-sparse":
        ingestion_id = "downsize-64-32"
    else:
        ingestion_id = "native-u32"

    if is_string:
        algorithm = "PhPrefix" if key_domain == "string-prefixes" else "PhString"
        layout_id = "string-layered"
        solver_id = "cpu-graphimpl3"
        hash_function = "MultiplyShiftR"
        hash_node_id = "MultiplyShiftR"
        runtime_id = "rawdog-jit" if platform in {"x86_64", "arm64"} else "aot-compiled"
        verification_id = "checked-span"
        primary_header = "PerfectHash/PhString.h"
        cmake_profile = "online-rawdog-jit"
        docs.extend(["user-guide/strings-and-prefixes/", "examples/"])
        examples.append(
            "examples/llm-tokenizer-perfecthash"
            if key_domain == "string-prefixes"
            else "examples/string-prefix-perfecthash"
        )
        rationale.append(
            f"{algorithm} indexes arbitrary byte spans (including embedded "
            "NULs) without caller padding, returning zero-based build IDs "
            "or PH_STRING_MISS."
        )
        if key_domain == "string-prefixes":
            rationale.append(
                "PhPrefixLongest pairs per-length perfect hash tables with a "
                "root bloom prefilter to prune dead prefix lengths on "
                "BPE/WordPiece token streams."
            )
    elif lifecycle == "hardware-rtl":
        algorithm = "Chm01"
        bipartite = needs_zero_safe
        fast_range = False
        layout_id = "chm-bipartite" if bipartite else "chm-and"
        solver_id = "cpu-graphimpl3"
        hash_function = "XorShiftMultiplyRX" if structured_keys else "MultiplyShiftR"
        hash_node_id = hash_function
        runtime_id = "rtl-verilog"
        verification_id = "checked-keys" if checked else "unchecked-index"
        cmake_profile = "full"
        primary_header = "PerfectHash/CompiledPerfectHash.h"
        docs.extend(["user-guide/offline-codegen/", "examples/"])
        examples.append("examples/hft-ticker-routing")
        rationale.append(
            "With fixed seeds, XorShiftMultiplyRX uses a wired right shift "
            "and XOR before one DSP multiplier per endpoint. The physical "
            "DSP block count depends on the target."
            if hash_function == "XorShiftMultiplyRX"
            else "Power-of-two And masking with MultiplyShiftR maps to 1 "
            "multiplier + wire bit-slices and dual-port BRAM reads in "
            "SystemVerilog for deterministic fixed-cycle latency."
        )
        if key_domain in {"u64-dense", "u128-wide"}:
            notes.append(
                AdvisorNote(
                    severity="warning",
                    code="rtl-wide-key",
                    message=(
                        "Pre-extract <=32 discriminative bits offline before "
                        "synthesizing the CHM ROM, and compare the full wide "
                        "key in a parallel pipeline register."
                    ),
                )
            )
    else:
        choose_pilot = (
            key_domain == "u64-dense"
            or (
                lifecycle == "persistent-mmap"
                and (
                    key_domain in {"u64-sparse", "u64-dense", "u128-wide"}
                    or priority == "memory-footprint"
                )
            )
            or (
                is_cuda
                and (
                    key_domain in {"u64-dense", "u128-wide"}
                    or priority == "memory-footprint"
                    or (checked and lifecycle == "gpu-device")
                )
            )
            or (
                lifecycle == "online-jit"
                and (
                    priority == "memory-footprint"
                    or (effective_count >= 1_000_000 and priority == "batch-throughput")
                )
            )
        )

        if choose_pilot and lifecycle == "offline-codegen":
            if key_domain == "u64-dense" and (is_cuda or host_language == "rust"):
                notes.append(
                    AdvisorNote(
                        severity="warning",
                        code="offline-u64-dense-c-only",
                        message=(
                            "Native 64-bit offline generation supports CPU C "
                            "with Chm01. For Rust or CUDA, the fallback shown "
                            "here uses online CompactPilot."
                        ),
                    )
                )
            else:
                choose_pilot = False

        if choose_pilot:
            compact_pilot = True
            algorithm = "CompactPilot"
            layout_id = "compact-pilot"
            if key_domain in {"u64-sparse", "u64-dense"}:
                ingestion_id = "native-u64"
            hash_function = "MultiplyShiftR"
            hash_node_id = "pilot-mixer"
            if is_cuda and lifecycle == "gpu-device":
                solver_id = "gpu-device-pilot"
                runtime_id = "cuda-runtime"
                primary_header = "PerfectHash/PerfectHashCudaDeviceView.cuh"
                cmake_profile = "full"
                docs.extend(["user-guide/cuda-gpu/", "user-guide/checked-lookups/"])
                examples.extend(
                    [
                        "examples/cpp-cuda-device-view-join-remap",
                        "examples/llm-inference-kernels",
                    ]
                )
                rationale.append(
                    "PhOnlineJitCreateTableFromDeviceKeys*Ex constructs a "
                    "CompactPilot MPHF directly from device columns using "
                    "CUB and cudaMallocAsync with zero PCIe key or table "
                    "transfers."
                )
            elif lifecycle == "persistent-mmap":
                solver_id = "cpu-pilot"
                runtime_id = "mmap-view"
                primary_header = (
                    "examples/persistent-columnar-and-elf/files.hpp"
                    if dictionary_export
                    else "PerfectHash/PerfectHashCudaDeviceView.cuh"
                )
                cmake_profile = "online-rawdog-jit"
                docs.extend(["examples/", "user-guide/checked-lookups/"])
                examples.append("examples/persistent-columnar-and-elf")
                rationale.append(
                    "Writing the immutable CompactPilot descriptor + "
                    "Remap/Pilots + OrderedKeys image lets readers mmap and "
                    "probe immediately with zero startup build or JIT."
                )
            elif is_cuda:
                solver_id = "cpu-pilot"
                runtime_id = (
                    "cuda-nvrtc" if priority == "scalar-latency" else "cuda-runtime"
                )
                primary_header = "PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh"
                cmake_profile = "full"
                docs.extend(["user-guide/cuda-gpu/", "user-guide/algorithms/"])
                examples.append("examples/cpp-console-online-cuda-nvrtc")
                rationale.append(
                    "CompactPilot packs the MPHF to ~2.68 bits/key so Pilots "
                    "(or the entire table) fit in GPU shared memory or L2 "
                    "cache."
                )
            else:
                solver_id = "cpu-pilot"
                runtime_id = (
                    "rawdog-jit" if platform in {"x86_64", "arm64"} else "aot-compiled"
                )
                primary_header = "PerfectHash/PerfectHashOnlineJit.h"
                cmake_profile = "online-rawdog-jit"
                docs.extend(["user-guide/online-jit/", "user-guide/algorithms/"])
                examples.append(
                    "examples/hpc-sparse-and-kmer"
                    if effective_count >= 1_000_000
                    else "examples/hft-ticker-routing"
                )
                rationale.append(
                    "CompactPilot produces a minimal [0, N) perfect hash at "
                    "~2.68 bits/key and handles full-width 64-bit keys "
                    "natively without downsizing limits."
                )
                if effective_count >= 250_000 or probe_pattern == "vector-batch":
                    rationale.append(
                        "Enable CompileFlags.DeepPrefetchBatch "
                        "on x64/ARM64 to pipeline a 32-key RawDog lookahead "
                        "ring across DRAM-bound batches."
                    )
            is_big_batch = probe_pattern == "vector-batch" or effective_count >= 250_000
            verification_id = (
                "checked-tag-rows"
                if checked and is_big_batch and not dictionary_export
                else ("checked-keys" if checked else "unchecked-index")
            )
        else:
            use_gpu_solver = is_cuda and (
                priority in {"fast-build", "cache-locality"}
                or effective_count >= 250_000
            )
            algorithm = "Chm02" if use_gpu_solver else "Chm01"
            solver_id = "gpu-chm02" if use_gpu_solver else "cpu-graphimpl3"

            wants_fastrange = (
                and_overflow
                or priority == "memory-footprint"
                or (effective_count > 16384 and host_language != "rust")
                or use_gpu_solver
            )

            if wants_fastrange:
                fast_range = True
                bipartite = True
                layout_id = "chm-fastrange"
                rationale.append(
                    "--UseFastRange uses about 2.10N vertices without rounding "
                    "to a power of two. FastRange uses 16-bit entries through "
                    "65,536 keys."
                )
            elif needs_zero_safe:
                bipartite = True
                layout_id = "chm-bipartite"
                rationale.append(
                    "--UseBipartiteGraph splits vertices into disjoint "
                    "halves, eliminating self-loops and supporting literal "
                    "key 0 across multiplicative hashes."
                )
            else:
                layout_id = "chm-and"
                rationale.append(
                    "Power-of-two And masking keeps vertex extraction to a "
                    "single shift/mask for minimum ALU latency."
                )

            if key_domain == "u64-dense":
                hash_function = "MultiplyShiftR" if fast_range else "MultiplyShiftRX"
                rationale.append(
                    "Chm01 generates native 64-bit C with MultiplyShiftR or "
                    "MultiplyShiftRX. The standalone _Unity.c file provides "
                    "Index for known keys and Lookup for exact membership."
                )
            elif structured_keys or (fast_range and effective_count >= 16_384):
                hash_function = "XorShiftMultiplyRX"
                rationale.append(
                    "XorShiftMultiplyRX folds high bits into low bits with "
                    "x ^ (x >> r) before multiplication. "
                    + (
                        "This can disrupt equal-sum 4-cycles on clustered "
                        "offsets or downsized keys at a fixed table size."
                        if structured_keys
                        else "For larger FastRange tables this extra mixing "
                        "reduces sensitivity to regular spacing in the keys."
                    )
                )
            elif fast_range:
                hash_function = "MultiplyShiftR"
                rationale.append(
                    "MultiplyShiftR rotates the 32-bit product before "
                    "FastRange reduces it to a bank index."
                )
            elif effective_count <= 16384 and priority == "scalar-latency":
                hash_function = "MultiplyShiftRX"
                rationale.append(
                    "MultiplyShiftRX collapses the final vertex mask into "
                    "the right shift (~6 cycles / 8 uops on x64, full NEON "
                    "vectorization on ARM64)."
                )
            else:
                hash_function = "MultiplyShiftR"
                rationale.append(
                    "MultiplyShiftR is the fastest general-purpose 3-seed "
                    "hash across scalar, SIMD GraphImpl=3 solving, and "
                    "RawDog JIT."
                )
            hash_node_id = hash_function

            if lifecycle == "offline-codegen":
                runtime_id = "aot-compiled"
                cmake_profile = "full"
                if offline_dense:
                    _, _, primary_header = _native_c_files(hash_function)
                else:
                    primary_header = "PerfectHash/CompiledPerfectHash.h"
                docs.append("user-guide/offline-codegen/")
                examples.append(
                    "examples/networking-ipv6-xdp"
                    if key_domain == "u128-wide"
                    else "examples/cmake-fetchcontent-consumer"
                )
            elif lifecycle == "persistent-mmap":
                runtime_id = "mmap-view"
                cmake_profile = "full"
                primary_header = "PerfectHash/PerfectHash.h"
                docs.extend(["user-guide/offline-codegen/", "examples/"])
                examples.append("examples/persistent-columnar-and-elf")
            elif is_cuda:
                runtime_id = (
                    "cuda-nvrtc" if priority == "scalar-latency" else "cuda-runtime"
                )
                cmake_profile = "full"
                primary_header = "PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh"
                docs.append("user-guide/cuda-gpu/")
                examples.append("examples/cpp-console-online-cuda-nvrtc")
            elif platform == "portable":
                runtime_id = "aot-compiled"
                cmake_profile = "full"
                primary_header = "PerfectHash/PerfectHashOnlineJit.h"
                notes.append(
                    AdvisorNote(
                        severity="info",
                        code="portable-no-jit",
                        message=(
                            "When executable JIT memory is unavailable, skip "
                            "compilation and query the table directly with "
                            "the portable C lookup routines."
                        ),
                    )
                )
                docs.append("user-guide/online-jit/")
                examples.append("examples/cpp-console-online-jit")
            else:
                runtime_id = "rawdog-jit"
                cmake_profile = "online-rawdog-jit"
                primary_header = (
                    "PerfectHash/PerfectHashOnlineRawdog.h"
                    if ingestion_id == "native-u32"
                    and not checked
                    and not use_gpu_solver
                    else "PerfectHash/PerfectHashOnlineJit.h"
                )
                docs.append("user-guide/online-jit/")
                examples.append(
                    "examples/sqlite-online-jit"
                    if probe_pattern == "vector-batch"
                    else "examples/cpp-console-online-rawdog-jit"
                )

            verification_id = (
                "checked-tag-rows"
                if checked
                and probe_pattern == "vector-batch"
                and key_domain != "u64-dense"
                else ("checked-keys" if checked else "unchecked-index")
            )

    if algorithm in {"Chm01", "Chm02"}:
        limit = _MAXIMUM_CHM_KEYS if fast_range else _MAXIMUM_AND_KEYS
        if effective_count > limit:
            layout = "FastRange" if fast_range else "power-of-two"
            raise ValueError(
                f"CHM with {layout} sizing accepts at most {limit:,} keys per table. "
                "Split the input into smaller tables."
            )

        if priority == "cache-locality":
            if effective_count < 512:
                notes.append(
                    AdvisorNote(
                        severity="info",
                        code="findbest-min-keys",
                        message=(
                            "Tables with <512 keys fit in a handful of "
                            "L1 lines; --FindBestGraph is skipped below "
                            "--MinNumberOfKeysForFindBestGraph=512 "
                            "unless overridden."
                        ),
                    )
                )
            else:
                if is_cuda or algorithm == "Chm02":
                    best_coverage_type = "HighestGpuSectorScore"
                    rationale.append(
                        "--FindBestGraph with HighestGpuSectorScore "
                        "packs assignments into 32-byte GPU memory "
                        "sectors. For a profiled hot set, use --KeysSubset with "
                        "LowestGpuSectorsThenCacheLines to break sector ties by "
                        "line count."
                    )
                elif probe_pattern == "sequential-window":
                    best_coverage_type = "LowestWindowedEndpointCacheLines"
                    rationale.append(
                        "LowestWindowedEndpointCacheLines minimizes "
                        "distinct 64B cache lines touched across "
                        "sliding 256-key windows."
                    )
                elif not bipartite and probe_pattern == "single-random":
                    best_coverage_type = (
                        "HighestNumberOfKeysWithVerticesMappingToSameCacheLine"
                    )
                    rationale.append(
                        "Same-cache-line coalescing maximizes keys whose "
                        "two CHM vertex loads hit the same 64B cache "
                        "line on non-bipartite And tables."
                    )
                elif probe_pattern == "single-random":
                    best_coverage_type = "HighestEndpointReadConcentration"
                    rationale.append(
                        "HighestEndpointReadConcentration maximizes the sum of "
                        "squared read counts per cache line. It counts both "
                        "endpoint loads, including reads of zero-valued roots, "
                        "even when the banks occupy disjoint lines."
                    )
                else:
                    best_coverage_type = "HighestHardwareLocalityScore"
                    rationale.append(
                        "HighestHardwareLocalityScore balances endpoint "
                        "line reuse with an L2 set-access chi-squared "
                        "penalty to prevent set pile-ups."
                    )
                if (
                    algorithm == "Chm01"
                    and lifecycle in {"offline-codegen", "persistent-mmap"}
                    and effective_count >= 65_536
                    and not offline_dense
                ):
                    if probe_pattern == "sequential-window":
                        tune_order = "Sorted"
                    elif probe_pattern == "single-random":
                        tune_order = "Random"
                    else:
                        tune_order = "Auto"
                    rationale.append(
                        "--TuneBestGraph tracks windowed cache lines (W256), "
                        "EndpointReadConcentration and windowed pages (P256) "
                        "in one pre-Assign pass, then runs an AB/BA lookup "
                        "tournament among distinct finalists on the target CPU."
                    )
                if lifecycle == "hardware-rtl":
                    rationale.append(
                        "This objective scores software lookups only. "
                        "It does not predict FPGA block RAM timing."
                    )
                docs.append("user-guide/cache-locality/")

        if (
            fast_range
            and effective_count >= 262_144
            and priority in {"cache-locality", "batch-throughput"}
        ):
            # Auto selects L3 (0.44N + 2.50N) at large counts. Reserve
            # two lines for alignment and a page for skew, in uint32 entries.
            caution = ""
            if 2.94 * effective_count + 2 * 16 + 1024 > 0xFFFFFFFF:
                caution = (
                    "Keep symmetric FastRange. At this size Auto can exceed "
                    "the uint32 vertex limit after alignment and skew. "
                )
            notes.append(
                AdvisorNote(
                    severity="info",
                    code="fastrange-asymmetry-preset",
                    message=(
                        f"{caution}--FastRangeAsymmetryPreset=Auto "
                        "(PhOnlineJitSetFastRangeOptions online) shrinks Bank 1 "
                        "toward L2/L3 cache size with +33 cache-line skew and "
                        "cold-leg-first loads. On 4 KiB pages, Auto initially "
                        "caps Bank 2 at 8 MiB if a symmetric bank would fit."
                    ),
                )
            )

    if (
        lifecycle == "offline-codegen"
        and algorithm == "Chm02"
        and key_domain == "u32-clustered"
        and not and_overflow
    ):
        notes.append(
            AdvisorNote(
                severity="info",
                code="fixed-seed1-contraction",
                message=(
                    "For fewer lookup instructions on nonzero keys, try a "
                    "separate first-winner Chm02 MultiplyShiftRX And build "
                    "with --UseFixedSeed1Contraction (--use-fixed-seed1-contraction "
                    "in ph create). Omit FastRange, bipartite and best-graph "
                    "options. Four Blackwell GPUs tested about 25M graphs/s "
                    "on a clustered address set."
                ),
            )
        )

    native_wide = (
        key_domain == "u128-wide" and lifecycle == "online-jit" and not is_cuda
    )
    if native_wide:
        rationale.append(
            "The native table keeps 16 bytes per key even for unchecked lookups."
        )
    if not is_cuda and lifecycle != "hardware-rtl":
        if key_domain == "u128-wide" and compact_pilot:
            notes.append(
                AdvisorNote(
                    severity="info",
                    code="pilot-aes",
                    message=(
                        "For CPU-only online tables, benchmark "
                        "CreateFlags.PilotAes (pilot_aes=True). "
                        "128-bit D32 lookups ran about 1.2x to 2.8x faster on "
                        "x86 AES-NI/VAES and Arm64 FEAT_AES. Keep the default "
                        "mapping for export."
                    ),
                )
            )
            notes.append(
                AdvisorNote(
                    severity="info",
                    code="pilot-first-projection",
                    message=(
                        "Without AES, try CreateFlags.PilotTryLow64 "
                        "(pilot_try_low64=True) or "
                        "CreateFlags.PilotTryFold "
                        "(pilot_try_fold=True), never both. "
                        "A collision triggers the normal projection planner. "
                        "Trying the low word first built one million unsorted "
                        "UUIDv4 keys 1.8x faster."
                    ),
                )
            )
        if is_string:
            notes.append(
                AdvisorNote(
                    severity="info",
                    code="string-aes",
                    message=(
                        "For symbols, URLs or paths of at least 16 bytes, declare "
                        "PH_STRING_CREATE_FLAGS Flags = {0}, set Flags.Aes = 1 "
                        "and call PhStringCreateEx(Keys, Count, &Flags). "
                        "Hardware AES projects 16-byte slices. Miss-heavy symbol "
                        "batches ran about 2.0x to 2.9x faster. Benchmark prefix "
                        "scans separately."
                    ),
                )
            )
        if effective_count >= 262_144:
            notes.append(
                AdvisorNote(
                    severity="info",
                    code="x3d-affinity",
                    message=(
                        "On AMD X3D chips with asymmetric 3D V-Cache, pass the "
                        "working set in bytes to query_recommended_cpu_affinity or "
                        "PhOnlineJitQueryRecommendedCpuAffinityForSize for a "
                        "CCD recommendation. The query never pins workers."
                    ),
                )
            )
            if algorithm == "Chm01" and key_domain.startswith("u32-"):
                notes.append(
                    AdvisorNote(
                        severity="info",
                        code="chm-stream64",
                        message=(
                            "For known members on Xeon or Cortex-X925, benchmark "
                            "PhOnlineJitIndex32BatchStreaming "
                            "(table.index_batch_streaming in Python). Stream64 "
                            "prefetches Bank 2 at a 64-key lead and requires "
                            "asymmetric FastRange with unequal banks."
                        ),
                    )
                )

    if host_language == "python":
        docs.append("user-guide/python-guide/")
    if checked and "user-guide/checked-lookups/" not in docs:
        docs.append("user-guide/checked-lookups/")
    if (
        key_domain in {"u64-sparse", "u64-dense", "u128-wide"}
        and "user-guide/key-widths/" not in docs
    ):
        docs.append("user-guide/key-widths/")
    if selected_preset is not None:
        if selected_preset.doc_path not in docs:
            docs.insert(0, selected_preset.doc_path)
        if selected_preset.example_path not in examples:
            examples.insert(0, selected_preset.example_path)

    fit_verdict: FitVerdict = "recommended"
    better_alternatives: list[AlternativeApproach] = []
    if workload_fit != "static-reused" and workload_fit in catalog.exit_ramps:
        ramp = catalog.exit_ramps[workload_fit]
        fit_verdict = "prefer-alternative"
        better_alternatives.append(
            AlternativeApproach(
                name=ramp.alternative_name,
                when_to_prefer=ramp.when_to_prefer,
                reason=ramp.reason,
            )
        )
        notes.insert(
            0,
            AdvisorNote(
                severity="warning",
                code=f"exit-ramp-{workload_fit}",
                message=(
                    f"{ramp.headline_prefix}: {ramp.reason} "
                    f"Recommended alternative: {ramp.alternative_name}."
                ),
            ),
        )
        docs.insert(0, "user-guide/when-to-use/")
    else:
        if is_cuda and lifecycle != "persistent-mmap":
            rule = catalog.caution_rules.get("gpu-amortization")
            if rule is not None:
                better_alternatives.append(rule)
        if (
            not is_cuda
            and checked
            and probe_pattern == "single-random"
            and lifecycle == "online-jit"
            and not is_string
        ):
            rule = catalog.caution_rules.get("cpu-miss-dependent")
            if rule is not None:
                better_alternatives.append(rule)
        if key_domain == "u64-dense" and effective_count >= 10_000_000:
            rule = catalog.caution_rules.get("genomics-spss")
            if rule is not None:
                better_alternatives.append(rule)
        if better_alternatives:
            fit_verdict = "caution"
            docs.append("user-guide/when-to-use/")

    docs = list(dict.fromkeys(docs))
    examples = list(dict.fromkeys(examples))

    python_table = (
        host_language == "python"
        and not is_cuda
        and (
            lifecycle == "online-jit"
            or (compact_pilot and lifecycle == "offline-codegen")
        )
        and _key_verify_width(key_domain) in (4, 8)
    )
    if (python_table or native_wide) and checked:
        verification_id = "checked-keys"

    footprints = _compute_footprints(
        key_count=effective_count,
        key_domain=key_domain,
        # CreateTable128Ex retains both limbs even for unchecked probes.
        checked=requested_check or native_wide,
        dictionary_export=dictionary_export,
        and_overflow=and_overflow,
        selected_id=layout_id,
        is_cuda=is_cuda,
        python_table=python_table,
        generated_c=(
            lifecycle == "offline-codegen" and not is_cuda and host_language != "rust"
        ),
    )
    selected_fp = next((fp for fp in footprints if fp.selected), footprints[0])

    snippets = _build_snippets(
        algorithm=algorithm,
        native_wide=native_wide,
        hash_function=hash_function,
        mask_function=mask_function,
        bipartite=bipartite,
        fast_range=fast_range,
        compact_pilot=compact_pilot,
        dictionary_export=dictionary_export,
        offline_dense=offline_dense,
        checked=checked,
        best_coverage_type=best_coverage_type,
        tune_order=tune_order,
        key_domain=key_domain,
        key_count=effective_count,
        lifecycle=lifecycle,
        platform=platform,
        probe_pattern=probe_pattern,
        cmake_profile=cmake_profile,
        use_cuda=use_cuda_build,
        selected_fp=selected_fp,
    )

    active_pipeline = {
        "ingestion": ingestion_id,
        "solver": solver_id,
        "layout": layout_id,
        "hash": hash_node_id,
        "runtime": runtime_id,
        "verification": verification_id,
    }

    mode_badge = (
        f"{algorithm}"
        if algorithm in {"CompactPilot", "PhString", "PhPrefix"}
        else (
            f"{algorithm} + FastRange + {hash_function}"
            if fast_range
            else (
                f"{algorithm} + Bipartite + {hash_function}"
                if bipartite
                else f"{algorithm} + {hash_function} + {mask_function}"
            )
        )
    )
    check_label = "Exact Membership" if checked else "Pure Unchecked Index"
    base_headline = f"{mode_badge} ({check_label})"
    total_str = _format_bytes(selected_fp.total_bytes)
    base_summary = (
        f"Recommended for {effective_count:,} keys ({key_domain}): "
        f"{selected_fp.index_bits_per_key:.2f} index bits/key "
        f"({total_str} total incl. verification, {selected_fp.cache_tier})."
    )
    if dictionary_export:
        base_summary = (
            f"For {effective_count:,} keys the MPHF uses "
            f"{selected_fp.index_bits_per_key:.2f} bits/key. The mapped dictionary "
            f"uses {total_str} including keys, row IDs, header and padding "
            f"({selected_fp.cache_tier})."
        )
        rationale.append(
            "The dictionary always checks membership. Each slot stores an "
            "8-byte key and a 4-byte row ID, even for guaranteed members."
        )
    if fit_verdict == "prefer-alternative" and workload_fit in catalog.exit_ramps:
        ramp = catalog.exit_ramps[workload_fit]
        headline = f"{ramp.headline_prefix} (Fallback: {base_headline})"
        summary = (
            f"SOTA Exit-Ramp: prefer {ramp.alternative_name}. "
            f"If your keys can be frozen/persisted instead, fallback PerfectHash "
            f"sizing for {effective_count:,} keys ({key_domain}) is "
            f"{selected_fp.index_bits_per_key:.2f} index bits/key "
            f"({total_str} total, {selected_fp.cache_tier})."
        )
    else:
        headline = base_headline
        summary = base_summary

    return AdvisorRecommendation(
        schema_version=catalog.schema_version,
        preset_id=selected_preset.id if selected_preset is not None else None,
        fit_verdict=fit_verdict,
        better_alternatives=better_alternatives,
        headline=headline,
        summary=summary,
        answers=resolved,
        answered_questions=answered,
        next_questions=unanswered,
        key_count=effective_count,
        algorithm=algorithm,
        layout=layout_id,
        hash_function=hash_function,
        mask_function=mask_function,
        bipartite=bipartite,
        fast_range=fast_range,
        compact_pilot=compact_pilot,
        checked_membership=checked,
        find_best_graph=best_coverage_type is not None,
        best_coverage_type=best_coverage_type,
        tune_best_graph=tune_order is not None,
        tune_best_graph_order=tune_order,
        cmake_build_profile=cmake_profile,
        use_cuda=use_cuda_build,
        primary_header=primary_header,
        active_pipeline=active_pipeline,
        rationale=rationale,
        notes=notes,
        footprints=footprints,
        selected_footprint=selected_fp,
        relevant_docs=docs,
        relevant_examples=examples,
        snippets=snippets,
    )


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        kib = math.floor((num_bytes / 1024.0) * 10.0 + 0.5) / 10.0
        return f"{kib:.1f} KiB"
    if num_bytes < 1024 * 1024 * 1024:
        mib = math.floor((num_bytes / (1024.0 * 1024.0)) * 100.0 + 0.5) / 100.0
        return f"{mib:.2f} MiB"
    gib = math.floor((num_bytes / (1024.0 * 1024.0 * 1024.0)) * 100.0 + 0.5) / 100.0
    return f"{gib:.2f} GiB"


def _build_snippets(
    *,
    algorithm: str,
    native_wide: bool,
    hash_function: str,
    mask_function: str,
    bipartite: bool,
    fast_range: bool,
    compact_pilot: bool,
    dictionary_export: bool,
    offline_dense: bool,
    checked: bool,
    best_coverage_type: str | None,
    tune_order: TuneOrder | None,
    key_domain: str,
    key_count: int,
    lifecycle: str,
    platform: str,
    probe_pattern: str,
    cmake_profile: str,
    use_cuda: bool,
    selected_fp: FootprintVariant,
) -> AdvisorSnippets:
    c_algo = "Chm02" if algorithm == "Chm02" else "Chm01"
    is_64 = key_domain in {"u64-sparse", "u64-dense"}
    wide_pilot = key_domain == "u128-wide" and compact_pilot
    keys_file = "keys/input64.keys" if is_64 else "keys/input.keys"
    if key_domain == "u128-wide":
        keys_file = "keys/projected32.keys"
    paths = f'"$PWD/{keys_file}" "$PWD/out"'
    native_c = offline_dense and algorithm == "Chm01"
    # Keep the offline CHM alternative separate from the online pilot mixer.
    structured_fallback = compact_pilot and key_domain in _CLUSTERED_OR_DOWNSIZED
    chm_hash = "XorShiftMultiplyRX" if structured_fallback else hash_function
    chm_limit = _MAXIMUM_CHM_KEYS if structured_fallback else _MAXIMUM_AND_KEYS
    ph_flags = [f"--hash-function {chm_hash}"]
    if c_algo == "Chm02":
        c_flags = ["--CuConcurrency=1", "--CuDevices=0"]
        ph_flags.extend(["--algorithm Chm02", "--maximum-concurrency 1"])
    else:
        c_flags = ["--GraphImpl=3"]
        ph_flags.append("--graph-impl 3")
    if fast_range or structured_fallback:
        c_flags.append("--UseFastRange")
        ph_flags.append("--fast-range")
    elif bipartite or (compact_pilot and key_domain != "u32-nonzero"):
        c_flags.append("--UseBipartiteGraph")
        ph_flags.append("--bipartite")
    else:
        ph_flags.append("--no-fast-range")
    if is_64:
        c_flags.append("--KeySizeInBytes=8")
        ph_flags.append("--key-size-bytes 8")
    if native_c:
        c_flags.append("--DisableImplicitKeyDownsizing")
        ph_flags.extend(
            ["--disable-implicit-key-downsizing", "--maximum-concurrency 1"]
        )
    elif lifecycle == "persistent-mmap":
        c_flags.append("--BinaryOnly")
        ph_flags.append("--binary-only")
    elif not checked and lifecycle == "offline-codegen":
        c_flags.append("--IndexOnly")
        ph_flags.append("--index-only")
    if best_coverage_type:
        c_flags.extend(["--FindBestGraph", f"--BestCoverageType={best_coverage_type}"])
        ph_flags.extend(
            ["--find-best-graph", f"--best-coverage-type {best_coverage_type}"]
        )
        if tune_order:
            c_flags.extend(["--TuneBestGraph", f"--TuneBestGraphOrder={tune_order}"])
            ph_flags.extend(
                ["--tune-best-graph", f"--tune-best-graph-order {tune_order}"]
            )
        else:
            c_flags.append("--BestCoverageAttempts=8")
            ph_flags.append("--best-coverage-attempts 8")
        # BestCoverageAttempts counts improvements. Scores can plateau.
        c_flags.append("--MaxAttempts=4096")
        ph_flags.append("--max-attempts 4096")
    else:
        c_flags.append("--MaxSolveAttempts=4096")
        ph_flags.append("--max-solve-attempts 4096")
    python_cli = f"ph create {paths} {' '.join(ph_flags)}"
    if native_c:
        table, directory, source = _native_c_files(hash_function)
        option = "use_fast_range" if fast_range else "use_bipartite_graph"
        probe = "Lookup" if checked else "Index"
        search_kwargs = (
            f'    find_best_graph=True, best_coverage_type="{best_coverage_type}",\n'
            "    best_coverage_attempts=8, max_attempts=4096,\n"
            if best_coverage_type
            else "    max_solve_attempts=4096,\n"
        )
        prefix = (
            "// Lookup returns UINT32_MAX on a miss."
            if checked
            else "#define CPH_OMIT_KEYS"
        )
        return AdvisorSnippets(
            c_cli=(
                f"PerfectHashCreate {paths} Chm01 {hash_function} And 1 "
                f"{' '.join(c_flags)}"
            ),
            python_cli=python_cli,
            cmake=(
                f"cmake -S {directory} -B build -DCMAKE_BUILD_TYPE=Release\n"
                f"cmake --build build --config Release --target Test_{table}"
            ),
            c_cpp=(
                f'{prefix}\n#include "{source}"\n\n'
                "uint32_t\nProbe(\n    uint64_t Key\n    )\n{\n"
                f"    return {table}_{probe}(Key);\n}}"
            ),
            python_api=(
                "from pathlib import Path\n"
                "from perfecthash.c_cli import run_create_command\n"
                "from perfecthash.models import CreateRequest\n\n"
                "run_create_command(CreateRequest(\n"
                f'    keys_path=Path("{keys_file}").resolve(),\n'
                '    output_dir=Path("out").resolve(),\n'
                f'    hash_function="{hash_function}", key_size_bytes=8,\n'
                f"    {option}=True, graph_impl=3,\n"
                "    disable_implicit_key_downsizing=True, maximum_concurrency=1,\n"
                f"{search_kwargs})).check_returncode()"
            ),
            cuda_cpp="// Native 64-bit Chm01 generates C for the CPU only.",
        )

    concurrency_arg = "1" if c_algo == "Chm02" else "0"
    c_cli = (
        f"PerfectHashCreate {paths} \\\n"
        f"  {c_algo} {chm_hash} {mask_function} {concurrency_arg} \\\n"
        f"  {' '.join(c_flags)}"
    )
    if dictionary_export:
        c_cli = (
            "# Build examples/persistent-columnar-and-elf. Put dictionary on PATH.\n"
            "# Export a CompactPilot index from unique little-endian uint64 keys.\n"
            "# Choose an unused output path.\n"
            f"dictionary build {keys_file} index.ph"
        )
    elif compact_pilot and (offline_dense or key_count > chm_limit):
        c_cli = (
            "# Online CompactPilot does not emit offline C. "
            "Use the C/C++ runtime API."
        )
    elif algorithm in {"PhString", "PhPrefix"}:
        c_cli = (
            "# The offline CLI accepts unsigned integer keys only.\n"
            "# For PhString.h and its library, follow the build instructions in\n"
            "# examples/string-prefix-perfecthash/README.md."
        )
    elif algorithm == "CompactPilot":
        if wide_pilot:
            c_cli = (
                "# This requires a separate successful 32-bit projection "
                "with PhDownsizeKeys128.\n" + c_cli
            )
        c_cli = (
            f"# Note: {algorithm} uses the Online SDK / C++17 or Python "
            "runtime API.\n"
            f"# Nearest offline CHM equivalent:\n{c_cli}"
        )

    if compact_pilot or lifecycle == "online-jit":
        py_algo = "pilot_mphf" if compact_pilot else "chm01"
        py_flags = [f"--algorithm {py_algo}"]
        if not compact_pilot:
            py_flags.append(f"--hash-function {hash_function}")
            if fast_range:
                py_flags.append("--fast-range")
            elif bipartite:
                py_flags.append("--bipartite")
            else:
                py_flags.append("--no-fast-range")
        if is_64 or wide_pilot:
            py_flags.append("--key-size-bytes 8")
        if probe_pattern == "vector-batch" or key_count >= 250_000:
            py_flags.append("--prefetch")
        online_keys = "keys/projected64.keys" if wide_pilot else keys_file
        online_cli = f"ph build-online {online_keys} {' '.join(py_flags)}"
        if platform == "portable":
            online_cli = (
                "# This command requests JIT compilation. For portable lookup, "
                "use the Python API with compile_jit=False.\n" + online_cli
            )
        if best_coverage_type:
            python_cli = f"{online_cli}\n# Ranked offline alternative\n# {python_cli}"
        else:
            python_cli = online_cli

    if dictionary_export:
        return AdvisorSnippets(
            c_cli=c_cli,
            python_cli=(
                "# In-memory verification only. Export with the C CLI command\n"
                f"# dictionary build {keys_file} index.ph\n"
                f"{python_cli}"
            ),
            cmake=(
                "# From the checkout root with the online SDK installed in ./sdk.\n"
                "# See examples/persistent-columnar-and-elf/README.md for setup.\n"
                "cmake -S examples/persistent-columnar-and-elf -B build-dictionary \\\n"
                '  -DCMAKE_PREFIX_PATH="$PWD/sdk" -DBUILD_TESTING=OFF \\\n'
                "  -DCMAKE_BUILD_TYPE=Release\n"
                "cmake --build build-dictionary --config Release --target dictionary"
            ),
            c_cpp=(
                "// C++17. Add the checkout root and sdk/include to the include path.\n"
                '#include "examples/persistent-columnar-and-elf/files.hpp"\n'
                "\n"
                "// Keep the verified index.ph immutable while mapped.\n"
                "persistent::Row FindRow(persistent::Key Key)\n"
                "{\n"
                '    static const persistent::Mapping File("index.ph");\n'
                "    static const persistent::View Index(File.Data, File.Size);\n"
                "    return Index.Find(Key);  // Zero-based row or persistent::Miss.\n"
                "}"
            ),
            python_api=(
                "import struct\n"
                "import subprocess\n"
                "from pathlib import Path\n"
                "from tempfile import TemporaryDirectory\n"
                "\n"
                "# Use the verified, immutable index.ph and put dictionary on PATH.\n"
                "with TemporaryDirectory() as tmp:\n"
                '    queries = Path(tmp) / "queries.u64"\n'
                '    rows = Path(tmp) / "rows.u32"\n'
                '    queries.write_bytes(struct.pack("<2Q", 0, 42))\n'
                '    cmd = ["dictionary", "probe", "index.ph", queries, rows]\n'
                "    subprocess.run(cmd, check=True)\n"
                '    for row in struct.unpack("<2I", rows.read_bytes()):\n'
                '        print("miss" if row == 0xFFFFFFFF else row)  # Zero-based row.'
            ),
            cuda_cpp=(
                "// For a verified, immutable index.ph, use the "
                "dictionary-gpu reader.\n"
                "// See examples/persistent-columnar-and-elf/README.md for CUDA setup."
            ),
        )
    elif algorithm in {"PhString", "PhPrefix"}:
        python_cli = (
            f"# Note: {algorithm} is exposed via the C/C++17 PhString SDK "
            "(PhString.h / PhString.hpp).\n"
            f"# Query the advisor from Python CLI instead:\n"
            f"ph advise --key-domain {key_domain}"
        )
    elif key_domain == "u128-wide":
        python_cli = (
            f"# Use PhDownsizeKeys128 to project to {64 if wide_pilot else 32} "
            "bits first. Check the result before writing the .keys file.\n"
            f"{python_cli}"
        )
    elif algorithm == "Chm02" and lifecycle == "online-jit":
        python_cli = (
            "# Note: GPU Chm02 solving runs via PerfectHashCreate or "
            "PerfectHashOnlineJit.h (CreateFlags.CudaSolve).\n"
            f"# CPU chm01 equivalent:\n{python_cli}"
        )

    if algorithm == "Chm01" and not fast_range and not bipartite:
        python_cli += (
            "\n# Rust JIT alternative uses Bipartite Pow2. "
            "Use the CLI above for Classic Pow2.\n"
            "# use perfecthash::{Context, HashFunction};\n"
            "# let table = Context::new()?.builder()\n"
            f"#     .hash_function(HashFunction::{hash_function})\n"
            f"#     .fast_range(false).exact({str(checked).lower()}).compile(&keys)?;"
        )

    cuda_cmake = (
        " \\\n  -DPERFECTHASH_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native"
        if use_cuda
        else ""
    )
    link_target = (
        "PerfectHash::PerfectHashCuda PerfectHash::PerfectHashOnline"
        if use_cuda
        else (
            "PerfectHash::PerfectHashOnlineCore"
            if cmake_profile == "online-rawdog-jit"
            else "PerfectHash::PerfectHashOnline"
        )
    )
    cmake = (
        f"cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \\\n"
        f"  -DPERFECTHASH_BUILD_PROFILE={cmake_profile}{cuda_cmake}\n"
        f"cmake --build build --parallel\n"
        f"# Consumer CMake target_link_libraries:\n"
        f"# target_link_libraries(app PRIVATE {link_target})"
    )

    create_flags: list[str] = []
    if compact_pilot:
        create_flags.append("CompactPilot")
        if native_wide:
            create_flags.append(
                "PilotTryLow64" if platform == "portable" else "PilotAes"
            )
    elif fast_range:
        create_flags.append("FastRange")
    elif bipartite:
        create_flags.append("Bipartite")
    if algorithm == "Chm02":
        create_flags.append("CudaSolve")
    create_decl = "PH_ONLINE_JIT_CREATE_FLAGS CreateFlags = {0};\n"
    create_setup = (
        "if (PhOnlineJitGetHashAbiVersion() != PH_ONLINE_JIT_HASH_ABI_VERSION) {\n"
        "    return -1;\n"
        "}\n"
    ) + "".join(f"CreateFlags.{field} = 1;\n" for field in create_flags)
    open_context = "Status = PhOnlineJitOpen(&Ctx);\n"
    solve_options = ""
    if algorithm == "Chm01":
        solve_options = "PhOnlineJitSetMaxSolveAttempts(Ctx, 4096)"
    elif algorithm == "Chm02":
        solve_options = "PhOnlineJitSetCudaSolveOptions(Ctx, 0, 1, 4096)"
    if solve_options:
        solve_options = f"if (Status == 0) {{\n    Status = {solve_options};\n}}\n"
    compile_call = (
        ""
        if platform == "portable"
        else "if (Status == 0) {\n"
        "    Status = PhOnlineJitCompileTable(\n"
        "        Ctx, Table, PhOnlineJitBackendAuto, 16, PhOnlineJitMaxIsaAuto);\n"
        "}\n"
    )
    cleanup = "PhOnlineJitReleaseTable(Table);\nPhOnlineJitClose(Ctx);\nreturn Status;"

    if algorithm in {"PhString", "PhPrefix"}:
        query_fn = "PhPrefixLongest" if algorithm == "PhPrefix" else "PhStringFind"
        query_arg = '{"alphabet", 8}' if algorithm == "PhPrefix" else '{"alpha", 5}'
        c_cpp = (
            "#include <PerfectHash/PhString.h>\n\n"
            'PH_STRING_VIEW Vocab[] = {{"alpha", 5}, {"beta", 4}};\n'
            "PPH_STRING_TABLE Table = PhStringCreate(Vocab, 2);\n"
            f"uint32_t Id = {query_fn}(Table, (PH_STRING_VIEW){query_arg});\n"
            "// Id == 0 on match, or PH_STRING_MISS (UINT32_MAX) on miss.\n"
            "PhStringDestroy(Table);"
        )
    elif native_wide:
        lookup = "PhOnlineJitFind128Batch" if checked else "PhOnlineJitIndex128Batch"
        c_cpp = (
            "#include <PerfectHash/PerfectHashOnlineJit.h>\n\n"
            "PH_ONLINE_JIT_CONTEXT *Ctx = NULL;\n"
            "PH_ONLINE_JIT_TABLE *Table = NULL;\n"
            "int32_t Status;\n"
            f"{create_decl}{create_setup}{open_context}"
            "if (Status == 0) {\n"
            "    Status = PhOnlineJitCreateTable128Ex(\n"
            f"        Ctx, PhOnlineJitHash{hash_function}, Keys128, Count,\n"
            "        &CreateFlags, &Table);\n"
            "}\n"
            f"{compile_call}"
            "if (Status == 0) {\n"
            f"    Status = {lookup}(Table, ProbeKeys128, ProbeCount, OutSlots);\n"
            "}\n"
            f"{cleanup}"
        )
    elif key_domain == "u128-wide":
        proj_bits = "64" if compact_pilot else "32"
        c_cpp = (
            "#include <PerfectHash/PerfectHashOnlineJit.h>\n\n"
            "PH_ONLINE_JIT_CONTEXT *Ctx = NULL;\n"
            "PH_ONLINE_JIT_TABLE *Table = NULL;\n"
            "PH_DOWNSIZE_PLAN128 Plan;\n"
            "int32_t Status;\n"
            f"{create_decl}{create_setup}{open_context}{solve_options}"
            "if (Status == 0) {\n"
            "    Status = PhDownsizeKeys128(\n"
            f"        Ctx, Keys128, Count, {proj_bits}, &Plan, ProjectedKeys);\n"
            "}\n"
            "if (Status == 0) {\n"
            f"    Status = PhOnlineJitCreateTable{proj_bits}Ex(\n"
            f"        Ctx, PhOnlineJitHash{hash_function}, ProjectedKeys, Count,\n"
            "        &CreateFlags, &Table);\n"
            "}\n"
            f"{compile_call}"
            "if (Status == 0) {\n"
            "    // Probe the first member. For arbitrary probes, verify the\n"
            "    // original 128-bit key against the key stored at the slot.\n"
            f"    Status = PhOnlineJitIndex{proj_bits}("
            "Table, ProjectedKeys[0], OutSlots);\n"
            "}\n"
            f"{cleanup}"
        )
    else:
        width = "64" if is_64 else "32"

        is_big_batch = probe_pattern == "vector-batch" or key_count >= 250_000
        compile_decl = compile_setup = ""
        compile_arg = "NULL"
        if is_big_batch and platform != "portable":
            field = "DeepPrefetchBatch" if compact_pilot else "PrefetchBatch"
            compile_decl = "PH_ONLINE_JIT_COMPILE_FLAGS CompileFlags = {0};\n"
            compile_setup = f"CompileFlags.{field} = 1;\n"
            compile_arg = "&CompileFlags"

        isa_cap = (
            "PhOnlineJitMaxIsaNeon" if platform == "arm64" else "PhOnlineJitMaxIsaAuto"
        )
        compile_call = (
            ""
            if platform == "portable"
            else "if (Status == 0) {\n"
            "    // Propagate JIT failures. Omit this block for portable lookup.\n"
            "    Status = PhOnlineJitCompileTableEx(\n"
            f"        Ctx, Table, PhOnlineJitBackendRawDogJit, 16, {isa_cap},\n"
            f"        {compile_arg}, NULL, NULL);\n"
            "}\n"
        )
        lookup_decl = lookup_setup = ""
        if checked:
            lookup_decl = (
                "size_t Row;\n"
                "uint32_t Slot;\n"
                "// Supply separate writable arrays of Count keys and row IDs.\n"
                "PH_ONLINE_JIT_VERIFY Verify = {\n"
                f"    sizeof(Verify), 0, Count, OrderedKeys{width}, SlotToRowId,\n"
                "    NULL, NULL\n"
                "};\n"
            )
            lookup_setup = (
                "for (Row = 0; Status == 0 && Row < Count; Row++) {\n"
                f"    Status = PhOnlineJitIndex{width}(Table, Keys[Row], &Slot);\n"
                "    if (Status == 0) {\n"
                f"        OrderedKeys{width}[Slot] = Keys[Row];\n"
                "        SlotToRowId[Slot] = (uint32_t)Row;\n"
                "    }\n"
                "}\n"
            )
            lookup_tail = (
                "    // Non-members write UINT32_MAX to OutRows[i].\n"
                f"    Status = PhOnlineJitLookupExact{width}(\n"
                "        Table, ProbeKeys, ProbeCount, &Verify, OutRows);\n"
            )
        elif probe_pattern == "vector-batch":
            lookup_tail = (
                f"    Status = PhOnlineJitIndex{width}Batch(\n"
                "        Table, ProbeKeys, ProbeCount, OutSlots);\n"
            )
        else:
            lookup_tail = (
                f"    Status = PhOnlineJitIndex{width}(Table, ProbeKey, OutSlots);\n"
            )
        c_cpp = (
            "#include <PerfectHash/PerfectHashOnlineJit.h>\n\n"
            "PH_ONLINE_JIT_CONTEXT *Ctx = NULL;\n"
            "PH_ONLINE_JIT_TABLE *Table = NULL;\n"
            "int32_t Status;\n"
            f"{create_decl}{compile_decl}{lookup_decl}"
            f"{create_setup}{compile_setup}{open_context}{solve_options}"
            "if (Status == 0) {\n"
            f"    Status = PhOnlineJitCreateTable{width}Ex(\n"
            f"        Ctx, PhOnlineJitHash{hash_function}, Keys, Count,\n"
            "        &CreateFlags, &Table);\n"
            "}\n"
            f"{compile_call}{lookup_setup}"
            "if (Status == 0) {\n"
            f"{lookup_tail}"
            "}\n"
            f"{cleanup}"
        )

    if platform == "portable":
        py_module, py_builder = "perfecthash.online", "build_jit_table"
        py_kwargs = ["compile_jit=False"]
        if compact_pilot:
            py_kwargs.append("compact_pilot=True")
    else:
        py_module, py_builder = "perfecthash", "build_table"
        py_kwargs = ['algorithm="pilot_mphf"' if compact_pilot else 'algorithm="chm01"']
    if not compact_pilot:
        py_kwargs.append(f'hash_function="{hash_function}"')
        if fast_range:
            py_kwargs.append("fast_range=True")
        elif bipartite:
            py_kwargs.append("bipartite=True")
        else:
            py_kwargs.append("fast_range=False")
    if native_wide:
        py_kwargs.append("key_size_bytes=16")
        if compact_pilot:
            py_kwargs.append(
                "pilot_try_low64=True" if platform == "portable" else "pilot_aes=True"
            )
    elif is_64:
        py_kwargs.append("key_size_bytes=8")
    if platform != "portable" and (
        probe_pattern == "vector-batch" or key_count >= 250_000
    ):
        py_kwargs.append("prefetch=True")
    if checked and native_wide:
        query = "    slots = table.lookup_exact_many(keys)  # 0xFFFFFFFF on a miss"
    elif checked:
        entry_bytes = 16 if is_64 else 8
        query = (
            f"    # Packed verification uses {entry_bytes} bytes per key.\n"
            "    slots = table.lookup_exact_many(keys)  # 0xFFFFFFFF on a miss"
        )
    else:
        py_kwargs.append("exact=False")
        query = "    slots = table.index_many(keys)"
    python_api = (
        f"from {py_module} import {py_builder}\n\n"
        f"with {py_builder}(keys, {', '.join(py_kwargs)}) as table:\n"
        f"{query}"
    )
    if algorithm in {"PhString", "PhPrefix"}:
        python_api = (
            f"# Note: {algorithm} byte-span/prefix dictionaries use PhString.h "
            "(C/C++17).\n"
            "# Python build_table() accepts integer keys."
        )
    elif key_domain == "u128-wide" and not native_wide:
        python_api = (
            "# For this target, project with PhDownsizeKeys128 (C/C++17).\n"
            "# Exact membership requires checking the original 128-bit keys."
        )
    elif algorithm == "Chm02":
        python_api = (
            "# Note: Python build_table() solves on CPU (Chm01 / CompactPilot).\n"
            "# Use CreateFlags.CudaSolve in PerfectHashOnlineJit.h for GPU Chm02.\n"
            f"{python_api}"
        )

    if compact_pilot:
        cuda_width = "128" if wide_pilot else "64" if is_64 else "32"
        cuda_type = "PH_KEY128" if wide_pilot else f"uint{cuda_width}_t"
        plan_param = " const PH_DOWNSIZE_PLAN128 &Plan," if wide_pilot else ""
        plan_arg = "&Plan, " if wide_pilot else ""
        plan_comment = (
            "// Plan is a verified host projection to 64 bits.\n" if wide_pilot else ""
        )
        stage_mode = (
            "perfecthash::cuda::staging::table"
            if selected_fp.index_bytes <= 96 * 1024
            else (
                "perfecthash::cuda::staging::pilots"
                if (selected_fp.index_bytes // 2) <= 96 * 1024
                else "perfecthash::cuda::staging::none"
            )
        )
        build_flags = row_param = row_arg = row_check = ""
        if checked or wide_pilot:
            view = "device_view128" if wide_pilot else f"device_view<{cuda_type}>"
            find = "find128" if wide_pilot else "find"
            if not wide_pilot:
                build_flags = "    Opts.Flags.OrderedKeys = 1;\n"
            build_flags += "    Opts.Flags.SlotToRowId = 1;\n"
            row_param = "const uint32_t *Rows, "
            row_arg = "Snap.SlotToRowId, "
            row_check = "!Snap.SlotToRowId || "
            probe = (
                f"        const uint32_t Slot = View.{find}(Probes[I]);\n"
                "        Out[I] = Slot == UINT32_MAX ? UINT32_MAX : Rows[Slot];\n"
            )
        else:
            view = f"static_mphf_ref<{cuda_type}>"
            probe = "        Out[I] = View.lookup(Probes[I]);  // Members only.\n"
        cuda_cpp = (
            "#include <PerfectHash/PerfectHashCudaDeviceView.cuh>\n\n"
            f"using PilotView = perfecthash::cuda::{view};\n\n"
            "__global__ void Probe(PilotView View,\n"
            f"                      {row_param}const {cuda_type} *Probes,\n"
            "                      size_t Count, uint32_t *Out)\n"
            "{\n"
            "    for (size_t I = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "         I < Count; I += blockDim.x * gridDim.x) {\n"
            f"{probe}"
            "    }\n"
            "}\n\n"
            "// Supply device arrays on the default stream.\n"
            f"{plan_comment}"
            "int32_t BuildAndProbe(\n"
            f"    const {cuda_type} *Keys, size_t Count,{plan_param}\n"
            f"    const {cuda_type} *Probes, size_t ProbeCount, uint32_t *Out)\n"
            "{\n"
            "    PH_ONLINE_JIT_CUDA_BUILD_OPTIONS Opts{};\n"
            "    PH_ONLINE_JIT_CUDA_TABLE *GpuTable = nullptr;\n"
            "    PH_ONLINE_JIT_CUDA_DEVICE_TABLE Snap{};\n"
            "    PilotView View{};\n"
            "    int32_t Status;\n"
            "    if (ProbeCount && (!Probes || !Out)) {\n"
            "        return PH_ONLINE_JIT_CUDA_E_INVALID_ARGUMENT;\n"
            "    }\n"
            "    Opts.SizeOfStruct = sizeof(Opts);\n"
            f"{build_flags}"
            f"    Status = PhOnlineJitCreateTableFromDeviceKeys{cuda_width}Ex(\n"
            f"        Keys, Count, {plan_arg}&Opts, &GpuTable);\n"
            "    if (Status != 0) {\n"
            "        return Status;\n"
            "    }\n"
            "    Snap.SizeOfStruct = sizeof(Snap);\n"
            "    Status = PhOnlineJitGetCudaDeviceTable(GpuTable, &Snap);\n"
            "    if (Status == 0) {\n"
            f"        if ({row_check}!PilotView::make(View, Snap)) {{\n"
            "            Status = PH_ONLINE_JIT_CUDA_E_INVARIANT;\n"
            "        } else {\n"
            "            Probe<<<128, 256>>>(\n"
            f"                View, {row_arg}Probes, ProbeCount, Out);\n"
            "            const auto Launch = cudaGetLastError();\n"
            "            const auto Sync = cudaStreamSynchronize(nullptr);\n"
            "            if (Launch != cudaSuccess || Sync != cudaSuccess) {\n"
            "                Status = PH_ONLINE_JIT_CUDA_E_RUNTIME;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    const auto Release = PhOnlineJitReleaseCudaTable(GpuTable, nullptr);\n"
            "    return Status != 0 ? Status : Release;\n"
            "}\n"
            f"// Recommended kernel staging for {key_count:,} keys: {stage_mode}"
        )
    else:
        ordered_arg = "d_ordered_build_keys" if checked else "nullptr"
        cuda_cpp = (
            "#include <PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh>\n\n"
            "PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR Desc{};\n"
            "Desc.SizeOfStruct = sizeof(Desc);\n"
            "PhOnlineJitGetCudaTableDescriptor(Table, &Desc);\n"
            "perfecthash::cuda::PLAN Plan{};\n"
            "perfecthash::cuda::Prepare(Plan, Desc, ProbeCount, false);\n"
            "perfecthash::cuda::Launch(\n"
            "    Plan, d_table_data, d_probe_keys, d_out_indexes,\n"
            f"    {ordered_arg}, stream);"
        )

    return AdvisorSnippets(
        c_cli=c_cli,
        python_cli=python_cli,
        cmake=cmake,
        c_cpp=c_cpp,
        python_api=python_api,
        cuda_cpp=cuda_cpp,
    )


def format_recommendation_markdown(rec: AdvisorRecommendation) -> str:
    file_label = (
        "Generated C" if rec.primary_header.endswith(".c") else "Primary Header"
    )
    mode_flag = (
        " (`--UseFastRange`)"
        if rec.fast_range
        else (" (`--UseBipartiteGraph`)" if rec.bipartite else "")
    )
    member_desc = (
        "checked-exact (UINT32_MAX on miss)"
        if rec.checked_membership
        else "pure unchecked Index(Key)"
    )
    cuda_flag = " `-DPERFECTHASH_USE_CUDA=ON`" if rec.use_cuda else ""
    lines = [
        f"# {rec.headline}",
        "",
        rec.summary,
    ]
    if rec.better_alternatives:
        heading = (
            "## Candid Fit Assessment: Prefer SOTA Alternative"
            if rec.fit_verdict == "prefer-alternative"
            else "## SOTA Crossover & Trade-Off Check"
        )
        lines.extend(["", heading])
        for alt in rec.better_alternatives:
            lines.append(f"- **Alternative**: `{alt.name}`")
            lines.append(f"  - *When to prefer*: {alt.when_to_prefer}")
            lines.append(f"  - *Why*: {alt.reason}")
    lines.extend(
        [
            "",
            "## Selected Pipeline",
            f"- **Fit Verdict**: `{rec.fit_verdict}`",
            f"- **Algorithm / Layout**: `{rec.algorithm}` (`{rec.layout}`)",
            (
                f"- **Hash / Mask**: `{rec.hash_function}` / "
                f"`{rec.mask_function}`{mode_flag}"
            ),
            f"- **Membership**: `{member_desc}`",
            (
                "- **CMake Profile**: "
                f"`-DPERFECTHASH_BUILD_PROFILE={rec.cmake_build_profile}`"
                f"{cuda_flag}"
            ),
            f"- **{file_label}**: `{rec.primary_header}`",
            "",
            "## Why This Configuration",
        ]
    )
    for item in rec.rationale:
        lines.append(f"- {item}")
    if rec.notes:
        lines.extend(["", "## Notes & Constraints"])
        for note in rec.notes:
            lines.append(f"- **[{note.severity.upper()}]** {note.message}")
    lines.extend(
        [
            "",
            "## Footprint Comparison",
            "| Layout | Index Bits/Key | Total Bytes | Cache Tier |",
            "|---|---:|---:|---|",
        ]
    )
    for fp in rec.footprints:
        marker = " **(recommended)**" if fp.selected else ""
        lines.append(
            f"| {fp.label}{marker} | {fp.index_bits_per_key:.2f} | "
            f"{_format_bytes(fp.total_bytes)} | {fp.cache_tier} |"
        )
    lines.extend(
        [
            "",
            "## Commands & Snippets",
            "### Python CLI",
            f"```bash\n{rec.snippets.python_cli}\n```",
            "### C CLI",
            f"```bash\n{rec.snippets.c_cli}\n```",
            "### C / C++17",
            f"```c\n{rec.snippets.c_cpp}\n```",
        ]
    )
    if rec.next_questions:
        rem = ", ".join(rec.next_questions)
        lines.extend(
            [
                "",
                "## Remaining Unspecified Axes (Using Defaults)",
                f"Specify any of `{rem}` to refine further.",
            ]
        )
    return "\n".join(lines)
