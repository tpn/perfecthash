# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import platform
import sys
import sysconfig
from pathlib import Path

from hatchling.builders.config import BuilderConfig
from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from packaging.tags import mac_platforms


def _native_platform() -> str:
    # These ctypes assets are independent of the Python ABI. Only auditwheel
    # can establish a manylinux policy after analyzing the bundled ELF files.
    if sys.platform == "darwin":
        target = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
        if target:
            major, minor = (target + ".0").split(".")[:2]
            return next(mac_platforms((int(major), int(minor)), platform.machine()))
        return next(mac_platforms())
    return sysconfig.get_platform().replace("-", "_").replace(".", "_")


class CustomBuildHook(BuildHookInterface[BuilderConfig]):
    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict[str, object]) -> None:
        force_include = build_data.setdefault("force_include", {})
        if not isinstance(force_include, dict):
            raise TypeError("Expected Hatch force_include to be a mapping")

        # The guide assets are generated and ignored by Git. Clean builds use
        # the core produced by perfecthash.dev.wasm_build in the Python tree.
        target = "perfecthash/_wasm/perfecthash-core.wasm"
        core = Path(self.root) / "docs/guide/assets/wasm/perfecthash-core.wasm"
        if not core.is_file():
            core = Path(self.root) / "python" / target
        if self.target_name == "sdist":
            force_include[str(core)] = f"python/{target}"
            return
        if self.target_name != "wheel":
            return
        if version != "editable":
            force_include[str(core)] = target

        native_root_value = self.config.get("native-root") or os.environ.get(
            "PERFECTHASH_PYTHON_NATIVE_ROOT"
        )
        if not native_root_value:
            return

        native_root = Path(native_root_value).expanduser().resolve()
        if not native_root.is_dir():
            raise RuntimeError(f"PerfectHash native root does not exist: {native_root}")

        binary_dir = native_root / "bin"
        library_dir = native_root / "lib"

        if binary_dir.is_dir():
            for path in sorted(binary_dir.iterdir()):
                if not path.is_file():
                    continue
                force_include[str(path)] = f"perfecthash/_native/bin/{path.name}"

        if library_dir.is_dir():
            for path in sorted(library_dir.iterdir()):
                if not path.is_file():
                    continue
                if path.suffix not in {".so", ".dylib", ".dll"}:
                    continue
                force_include[str(path)] = f"perfecthash/_native/lib/{path.name}"

        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{_native_platform()}"
