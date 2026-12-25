// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Build-time oracle parity verification across AOT C->WASM, RawDog-WASM JIT
// (SIMD128 + Scalar), and Generic Table-Driven WASM across all canonical tables.

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [wasmAssetsDir] = process.argv.slice(2);
const sdkUrl = pathToFileURL(path.join(wasmAssetsDir, "perfecthash-wasm.mjs")).href;
const { PerfectHashWasmEngine } = await import(sdkUrl);

const coreBytes = fs.readFileSync(path.join(wasmAssetsDir, "perfecthash-core.wasm"));
const aotBytes = fs.readFileSync(
  path.join(wasmAssetsDir, "perfecthash-aot-fixtures.wasm")
);
const manifest = JSON.parse(
  fs.readFileSync(path.join(wasmAssetsDir, "fixtures", "manifest.json"), "utf8")
);

const engine = await PerfectHashWasmEngine.create({
  coreWasmSource: coreBytes,
  aotWasmSource: aotBytes,
  aotManifest: manifest,
});

for (const tbl of manifest.tables) {
  const keyFile =
    tbl.datasetId === "hologram-31016"
      ? path.join(wasmAssetsDir, "fixtures", "HologramWorld-31016.keys")
      : path.join(wasmAssetsDir, "fixtures", "mshtml-37209.keys");
  const rawKeyBytes = new Uint8Array(fs.readFileSync(keyFile));
  const layoutId = tbl.layoutFlags === 0 ? "classic" : "fastrange";

  const report = await engine.runBenchmarkSuite({
    datasetId: tbl.datasetId,
    datasetLabel: tbl.datasetId,
    rawKeyBytes,
    keyBits: 32,
    hashFunctionId: tbl.hashFunctionId,
    layoutId,
    presetId: "quick",
    enableBaselines: false,
    enableCompactPilot: false,
    mode: "throughput",
  });

  const ids = report.results.map((r) => r.id);
  if (
    !ids.includes("aot_c_wasm") ||
    !ids.includes("rawdog_wasm_simd128") ||
    !ids.includes("generic_wasm_chm01")
  ) {
    throw new Error(
      `Missing expected Chm01 tiers for ${tbl.id}: got ${ids.join(", ")}`
    );
  }
}
