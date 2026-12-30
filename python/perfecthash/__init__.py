# Copyright (c) 2018 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from ._version import __version__

if TYPE_CHECKING:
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
        DownsizePlan128,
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
    "DownsizePlan128",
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

_EXPORT_MODULES: dict[str, str] = {
    "AdvisorCatalog": ".advisor",
    "AdvisorPreset": ".advisor",
    "AdvisorQuestion": ".advisor",
    "AdvisorRecommendation": ".advisor",
    "AlternativeApproach": ".advisor",
    "ExitRampRule": ".advisor",
    "advise_configuration": ".advisor",
    "load_advisor_catalog": ".advisor",
    "GOOD_HASH_FUNCTIONS": ".hash_functions",
    "GoodHashFunction": ".hash_functions",
    "CpuAffinityRecommendation": ".online.jit",
    "DownsizePlan128": ".online.jit",
    "query_recommended_cpu_affinity": ".online.jit",
    "BuildTableOptions": ".table",
    "Table": ".table",
    "TableAlgorithm": ".table",
    "TableBackend": ".table",
    "build_table": ".table",
    "WasmBundleMetadata": ".wasm",
    "inspect_wasm_bundle": ".wasm",
    "pack_wasm_bundle": ".wasm",
    "pack_wasm_bundle_from_cpp_header": ".wasm",
}


def __getattr__(name: str) -> object:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    value: object = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
