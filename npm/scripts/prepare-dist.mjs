// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import { copyFileSync, mkdirSync, readFileSync, rmSync } from "node:fs";

const root = new URL("../", import.meta.url);
const dist = new URL("dist/", root);
rmSync(dist, { recursive: true, force: true });
mkdirSync(dist);

// A stale local guide build must never silently change the release tarball.
// Refresh the checked-in copy explicitly after rebuilding the guide core.
const name = "perfecthash-core.wasm";
const prebuilt = new URL(`prebuilt/${name}`, root);
const refresh = process.argv.includes("--from-guide");
const source = refresh ? new URL(`../docs/guide/assets/wasm/${name}`, root) : prebuilt;
const core = new WebAssembly.Instance(new WebAssembly.Module(readFileSync(source)));
if (core.exports.PhWasmGetAbiVersion() !== 1) {
  throw new Error("Expected a PerfectHash WASM ABI v1 core");
}
if (refresh) copyFileSync(source, prebuilt);
copyFileSync(source, new URL(name, dist));

for (const file of ["perfecthash-wasm.mjs", "rawdog-wasm-jit.mjs"]) {
  copyFileSync(new URL(`../wasm/js/${file}`, root), new URL(file, dist));
}
for (const file of ["LICENSE", "THIRD-PARTY-NOTICES.md"]) {
  copyFileSync(new URL(`../${file}`, root), new URL(file, dist));
  copyFileSync(new URL(file, dist), new URL(file, root));
}
