# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Stage an Arm pilot-prefetch control without editing the registry or checkout."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess


def replace_once(path, old, new):
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise RuntimeError(f"unexpected source in {path}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def dependency(directory, option):
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version=1", option], cwd=directory))
    package, = [p for p in metadata["packages"]
                if p["name"] == "ptr_hash" and p["version"] == "1.1.0"]
    return Path(package["manifest_path"]).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new build directory")
    dest = parser.parse_args().destination
    src = Path(__file__).resolve().parent
    crate = dependency(src, "--locked")
    dest.mkdir(parents=True)
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(src / name, dest / name)
    (dest / "src").mkdir()
    shutil.copyfile(src / "src/main.rs", dest / "src/main.rs")
    shutil.copytree(crate, dest / "ptr_hash")
    # The bucket and pilots are private. Patch only the disabled hint at
    # the upstream stream producer's existing prefetch site.
    replace_once(dest / "ptr_hash/src/util.rs",
                 "        // TODO: Put this behind a feature flag.\n"
                 "        // std::arch::aarch64::_prefetch(ptr as *const i8, "
                 "std::arch::aarch64::_PREFETCH_LOCALITY3);",
                 '        std::arch::asm!("prfm pldl1keep, [{addr}]",\n'
                 '            addr = in(reg) ptr, options(nostack, readonly, preserves_flags));')
    with (dest / "Cargo.toml").open("a", encoding="utf-8") as manifest:
        manifest.write('\n[patch.crates-io]\nptr_hash = { path = "ptr_hash" }\n')
    # Label only after Cargo resolves the private copy in the staged lockfile.
    if dependency(dest, "--offline") != (dest / "ptr_hash").resolve():
        raise RuntimeError("Cargo did not select the patched dependency")
    replace_once(dest / "src/main.rs", '"ptrhash-stock"', '"ptrhash-prfm"')


if __name__ == "__main__":
    main()
