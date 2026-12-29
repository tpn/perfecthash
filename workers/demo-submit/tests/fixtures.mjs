// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { readFileSync } from "node:fs";
import { demoCatalog } from "../catalog.mjs";

const read = name => new Uint8Array(readFileSync(new URL("../../../" + name, import.meta.url))).buffer;
export const coreModule = new WebAssembly.Module(read("docs/guide/assets/wasm/perfecthash-core.wasm"));
export const datasets = {
  "hologram-31016": read("keys/HologramWorld-31016.keys"),
  "mshtml-37209": read("data/mshtml-37209.keys"),
};
export const catalog = demoCatalog(coreModule, datasets);
export const tables = Object.fromEntries(
  Object.entries(catalog).map(([id, all]) => [id, all.filter(t => t.layoutFlags === 3)]),
);
