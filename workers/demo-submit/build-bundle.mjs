// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import shared from "../../docs/guide/assets/ph-demo-submit-config.js";
import { demoCatalog } from "./catalog.mjs";
import { service } from "./worker.mjs";

const here = fileURLToPath(new URL(".", import.meta.url));
const source = name => join(here, name);

export function build(out = source("dist")) {
  mkdirSync(out, { recursive: true });
  const stage = (name, path) => {
    const value = readFileSync(source("../../" + path));
    writeFileSync(join(out, name), value);
    return new Uint8Array(value).buffer;
  };
  const wasm = "perfecthash-core.wasm";
  const core = new WebAssembly.Module(stage(wasm, "docs/guide/assets/wasm/" + wasm));
  const data = {
    "hologram-31016": stage("hologram-31016.keys", "keys/HologramWorld-31016.keys"),
    "mshtml-37209": stage("mshtml-37209.keys", "data/mshtml-37209.keys"),
  };
  const catalog = demoCatalog(core, data);
  shared.createOracle(core, data, catalog); // Reject stale or incompatible assets at build time.
  const code = [
    readFileSync(source("github.mjs"), "utf8"),
    "const demoWasmCommit = " + JSON.stringify(shared.demoWasmCommit) + ";",
    shared.createOracle.toString(), shared.phDemoFiles.toString(), service.toString(),
    'import core from "./perfecthash-core.wasm";',
    'import hologram from "./hologram-31016.keys";',
    'import mshtml from "./mshtml-37209.keys";',
    'const datasets = {"hologram-31016": hologram, "mshtml-37209": mshtml};',
    "const verify = createOracle(core, datasets, " + JSON.stringify(catalog) + ");",
    "export default service(verify, phDemoFiles, upsert);",
  ].join("\n\n");
  writeFileSync(join(out, "index.mjs"), code + "\n");
  const metadata = { main_module: "index.mjs", compatibility_date: "2026-12-01", bindings: [] };
  writeFileSync(join(out, "metadata.json"), JSON.stringify(metadata, null, 2) + "\n");
  copyFileSync(source("wrangler.toml.example"), join(out, "wrangler.toml.example"));
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  build(process.argv[2]);
}
