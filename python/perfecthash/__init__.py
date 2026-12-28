from __future__ import annotations

from ._version import __version__
from .advisor import (
    AdvisorCatalog,
    AdvisorPreset,
    AdvisorQuestion,
    AdvisorRecommendation,
    AlternativeApproach,
    ExitRampRule,
    advise_configuration,
    load_advisor_catalog,
)
from .hash_functions import GOOD_HASH_FUNCTIONS, GoodHashFunction
from .online.jit import (
    CpuAffinityRecommendation,
    query_recommended_cpu_affinity,
)
from .table import (
    BuildTableOptions,
    Table,
    TableAlgorithm,
    TableBackend,
    build_table,
)
from .wasm import (
    WasmBundleMetadata,
    inspect_wasm_bundle,
    pack_wasm_bundle,
    pack_wasm_bundle_from_cpp_header,
)

__all__ = [
    "GOOD_HASH_FUNCTIONS",
    "AdvisorCatalog",
    "AdvisorPreset",
    "AdvisorQuestion",
    "AdvisorRecommendation",
    "AlternativeApproach",
    "BuildTableOptions",
    "CpuAffinityRecommendation",
    "ExitRampRule",
    "GoodHashFunction",
    "Table",
    "TableAlgorithm",
    "TableBackend",
    "WasmBundleMetadata",
    "__version__",
    "advise_configuration",
    "build_table",
    "inspect_wasm_bundle",
    "load_advisor_catalog",
    "pack_wasm_bundle",
    "pack_wasm_bundle_from_cpp_header",
    "query_recommended_cpu_affinity",
]
