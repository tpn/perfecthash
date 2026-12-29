// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import { copyFileSync, existsSync, mkdirSync, rmSync } from "node:fs";

const root = new URL("../", import.meta.url);
const dist = new URL("dist/", root);
rmSync(dist, { recursive: true, force: true });
mkdirSync(dist);

// Guide assets are generated and ignored by Git. Keep a core built from
// the same C source for contributors with only Node and npm installed.
const name = "perfecthash-core.wasm";
const guide = new URL(`../docs/guide/assets/wasm/${name}`, root);
const core = existsSync(guide) ? guide : new URL(`prebuilt/${name}`, root);
copyFileSync(core, new URL(name, dist));

for (const file of ["perfecthash-wasm.mjs", "rawdog-wasm-jit.mjs"]) {
  copyFileSync(new URL(`../wasm/js/${file}`, root), new URL(file, dist));
}
for (const file of ["LICENSE", "THIRD-PARTY-NOTICES.md"]) {
  copyFileSync(new URL(`../${file}`, root), new URL(file, dist));
  copyFileSync(new URL(file, dist), new URL(file, root));
}
