# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

"""Link Index from a generated GNU Make archive without supplying the keys."""

import subprocess
import sys
import tempfile
from pathlib import Path


create, make, compiler, archiver = sys.argv[1:]
with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
    source = Path(tmp) / "K.txt"
    source.write_text("0x8000000000000001\n0x8000000000000002\n0x8100000000000001\n")
    output = Path(tmp) / "out"
    output.mkdir()
    name = "K_Chm01_MultiplyShiftRX_And"
    table = output / f"{name}_Native64"
    archive = f"lib{name}.a"
    caller = Path(tmp) / "caller.c"
    caller.write_text(f"""/*++

    Verify that a static archive supplies its own key dependencies.

--*/

#include "{name}.h"

int
main(
    void
    )
{{
    return CompiledPerfectHash_{name}_Index(0x8100000000000001ULL) != 2u;
}}
""")

    # Rebuild in place to catch a stale _Keys.o after key inclusion changes.
    for flags in ([], ["--DoNotIncludeKeysInCompiledDll"]):
        subprocess.run([create, source, output, "Chm01", "MultiplyShiftRX",
                        "And", "1", "--Quiet", "--IndexOnly", "--UseBipartiteGraph",
                        "--DisableImplicitKeyDownsizing", *flags],
                       check=True, timeout=60)
        subprocess.run([make, "-B", f"CC={compiler}", f"AR={archiver}", archive],
                       cwd=table, check=True, timeout=60)
        members = subprocess.check_output([archiver, "t", archive], cwd=table,
                                          text=True, timeout=30).splitlines()
        if (f"{name}_Keys.o" in members) != (not flags):
            raise AssertionError(f"Unexpected archive members {members}")
        subprocess.run([compiler, "-I.", "-I..", caller, archive, "-o", "caller"],
                       cwd=table, check=True, timeout=60)
        subprocess.run([table / "caller"], check=True, timeout=30)
