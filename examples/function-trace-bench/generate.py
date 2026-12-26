# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
"""Build four banks of distinct functions. Every fifth node calls a hot parent."""

import sys
from pathlib import Path

for phase, suffix in enumerate(
    ("bootstrap", "parse_compile", "compute_vm", "teardown")
):
    module = f"phase{phase}_{suffix}"
    source = [
        """// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#include "workload.hpp"
#ifdef _MSC_VER
#define NOINLINE __declspec(noinline)
#else
#define NOINLINE __attribute__((noinline))
#endif
"""
    ]
    names = []
    for idx in range(1024):
        name = f"{module}_{idx}"
        parent = f"    X = {names[idx // 5]}(X);\n" if idx and idx % 5 == 0 else ""
        salt = (phase * 1024 + idx + 1) * 2654435761 % 2**32
        source.append(f"""extern "C" NOINLINE uint32_t {name}(uint32_t X)
{{
{parent}    volatile uint32_t State = X ^ {salt}u;
    return (State >> 7) + X * 33u;
}}
""")
        names.append(name)
    source.append(f"Node Bank{phase}[] = {{\n    " + ",\n    ".join(names) + "\n};\n")
    (Path(sys.argv[1]) / f"{module}.cpp").write_text("".join(source))
