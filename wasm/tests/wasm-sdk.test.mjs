// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// End-to-end Node.js test suite for the freestanding PerfectHash WASM runtime,
// dynamic RawDog-WASM bytecode JIT (Scalar & SIMD128), AOT canonical fixtures,
// key/bundle parsers, and leaderboard exporters.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  HASH_CATALOG,
  LAYOUT_CATALOG,
  PerfectHashWasmEngine,
  compileRawDogWasmJit,
  formatLeaderboardCsv,
  formatMarkdownSummary,
  inspectBundleHeader,
  parseKeysOrBundle,
  readTableDescriptor,
  supportsWasmSimd128,
} from "../js/perfecthash-wasm.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const WASM_ASSETS_DIR = path.join(REPO_ROOT, "docs", "guide", "assets", "wasm");

function loadEngineSyncParts() {
  const coreBytes = fs.readFileSync(
    path.join(WASM_ASSETS_DIR, "perfecthash-core.wasm")
  );
  const aotBytes = fs.readFileSync(
    path.join(WASM_ASSETS_DIR, "perfecthash-aot-fixtures.wasm")
  );
  const manifest = JSON.parse(
    fs.readFileSync(
      path.join(WASM_ASSETS_DIR, "fixtures", "manifest.json"),
      "utf8"
    )
  );
  return { coreBytes, aotBytes, manifest };
}

test("RawDog-WASM Scalar & SIMD128 parity across all 6 hashes and 4 layouts", async () => {
  const { coreBytes } = loadEngineSyncParts();
  const engine = await PerfectHashWasmEngine.create({ coreWasmSource: coreBytes });
  const E = engine.E;
  const mem = engine.memory;

  assert.equal(E.PhWasmGetAbiVersion(), 1);
  assert.equal(supportsWasmSimd128(), true);

  const n = 1543;
  const kPtr = E.PhWasmAlloc(n * 4, 16);
  assert.equal(E.PhWasmGenerateKeys32(20261224n, n, 0, kPtr), 0);

  const qCount = 2053; // non-multiple of 4 exercises SIMD128 scalar tail
  const qPtr = E.PhWasmAlloc(qCount * 4, 16);
  assert.equal(E.PhWasmPrepareQueries32(kPtr, n, qCount, 99n, qPtr), 0);
  const outPtr = E.PhWasmAlloc(8, 8);

  for (const h of HASH_CATALOG) {
    for (const layout of Object.values(LAYOUT_CATALOG)) {
      const mark = E.PhWasmGetHeapMark();
      const st = E.PhWasmSolveChm01(
        kPtr,
        n,
        4,
        h.id,
        layout.flags,
        512,
        4242n,
        outPtr
      );
      assert.equal(st, 0, `Solve failed for ${h.name} / ${layout.id}`);
      const descPtr = new DataView(mem.buffer).getUint32(outPtr, true);
      assert.equal(E.PhWasmVerifyTable(descPtr, kPtr, n), 0);

      const desc = readTableDescriptor(mem.buffer, descPtr);
      const jit = compileRawDogWasmJit(desc, mem);
      assert.equal(jit.simdCompiled, true);

      const cTp = E.PhWasmBenchThroughput32(descPtr, qPtr, qCount, 2) >>> 0;
      const jTp = jit.exports.benchThroughput(qPtr, qCount, 2) >>> 0;
      const sTp = jit.exports.benchThroughputSimd128(qPtr, qCount, 2) >>> 0;
      assert.equal(jTp, cTp, `Scalar throughput mismatch: ${h.name} ${layout.id}`);
      assert.equal(sTp, cTp, `SIMD128 throughput mismatch: ${h.name} ${layout.id}`);

      const cLat = E.PhWasmBenchLatency32(descPtr, qPtr, 1023, 512) >>> 0;
      const jLat = jit.exports.benchLatency(qPtr, 1023, 512) >>> 0;
      assert.equal(jLat, cLat, `Latency mismatch: ${h.name} ${layout.id}`);

      E.PhWasmRewindHeap(mark);
    }
  }
});

test("64-bit DownsizeBitmap Chm01 and full-entropy 64-bit CompactPilot", async () => {
  const { coreBytes } = loadEngineSyncParts();
  const engine = await PerfectHashWasmEngine.create({ coreWasmSource: coreBytes });
  const E = engine.E;
  const mem = engine.memory;
  const outPtr = E.PhWasmAlloc(8, 8);

  // 1. Sparse 64-bit -> 32-bit DownsizeBitmap + RawDog 64-bit JIT
  const n64 = 4096;
  const k64Ptr = E.PhWasmAlloc(n64 * 8, 16);
  assert.equal(E.PhWasmGenerateKeys64(777n, n64, 1, k64Ptr), 0);
  const q64Ptr = E.PhWasmAlloc(2048 * 8, 16);
  assert.equal(E.PhWasmPrepareQueries64(k64Ptr, n64, 2048, 11n, q64Ptr), 0);

  assert.equal(E.PhWasmSolveChm01(k64Ptr, n64, 8, 5, 3, 256, 99n, outPtr), 0);
  const chmPtr = new DataView(mem.buffer).getUint32(outPtr, true);
  assert.equal(E.PhWasmVerifyTable(chmPtr, k64Ptr, n64), 0);
  const chmDesc = readTableDescriptor(mem.buffer, chmPtr);
  assert.notEqual(chmDesc.downsizeBitmap, 0n);

  const jit64 = compileRawDogWasmJit(chmDesc, mem);
  assert.equal(
    jit64.exports.benchThroughput(q64Ptr, 2048, 2) >>> 0,
    E.PhWasmBenchThroughput64(chmPtr, q64Ptr, 2048, 2) >>> 0
  );

  // 2. Full-entropy 64-bit CompactPilot (~2.55 bpk)
  const nFull = 20000;
  const kFullPtr = E.PhWasmAlloc(nFull * 8, 16);
  assert.equal(E.PhWasmGenerateKeys64(888n, nFull, 0, kFullPtr), 0);
  assert.equal(E.PhWasmSolveCompactPilot(kFullPtr, nFull, 8, 64, 123n, outPtr), 0);
  const pilotPtr = new DataView(mem.buffer).getUint32(outPtr, true);
  assert.equal(E.PhWasmVerifyTable(pilotPtr, kFullPtr, nFull), 0);
  const pilotDesc = readTableDescriptor(mem.buffer, pilotPtr);
  assert.ok(
    pilotDesc.bitsPerKey > 2.3 && pilotDesc.bitsPerKey < 3.0,
    `Unexpected CompactPilot bits/key: ${pilotDesc.bitsPerKey}`
  );
});

test("Rejects duplicate keys and zero key in Classic non-bipartite Chm01", async () => {
  const { coreBytes } = loadEngineSyncParts();
  const engine = await PerfectHashWasmEngine.create({ coreWasmSource: coreBytes });
  const E = engine.E;
  const mem = engine.memory;
  const outPtr = E.PhWasmAlloc(8, 8);

  const dup = new Uint32Array([10, 20, 30, 20, 50, 60, 70, 80]);
  const dupPtr = E.PhWasmAlloc(dup.byteLength, 16);
  new Uint8Array(mem.buffer, dupPtr, dup.byteLength).set(new Uint8Array(dup.buffer));
  assert.equal(E.PhWasmSolveChm01(dupPtr, dup.length, 4, 5, 3, 64, 1n, outPtr), 3);
  assert.equal(E.PhWasmSolveCompactPilot(dupPtr, dup.length, 4, 16, 1n, outPtr), 3);

  const withZero = new Uint32Array([0, 11, 22, 33, 44, 55, 66, 77]);
  const zeroPtr = E.PhWasmAlloc(withZero.byteLength, 16);
  new Uint8Array(mem.buffer, zeroPtr, withZero.byteLength).set(
    new Uint8Array(withZero.buffer)
  );
  // Classic non-bipartite rejects literal 0 (status 4), whereas FastRange succeeds (status 0)!
  assert.equal(E.PhWasmSolveChm01(zeroPtr, withZero.length, 4, 5, 0, 64, 1n, outPtr), 4);
  assert.equal(E.PhWasmSolveChm01(zeroPtr, withZero.length, 4, 5, 3, 64, 1n, outPtr), 0);

  // 64-bit {0..1000} with Classic layout (flags=0) must return status 4 immediately (no infinite loop!)
  const zero64 = new BigUint64Array(1001);
  for (let i = 0; i <= 1000; i++) {
    zero64[i] = BigInt(i);
  }
  const zero64Ptr = E.PhWasmAlloc(zero64.byteLength, 16);
  new Uint8Array(mem.buffer, zero64Ptr, zero64.byteLength).set(
    new Uint8Array(zero64.buffer)
  );
  assert.equal(E.PhWasmSolveChm01(zero64Ptr, zero64.length, 8, 5, 0, 64, 1n, outPtr), 4);
  assert.equal(E.PhWasmSolveChm01(zero64Ptr, zero64.length, 8, 5, 3, 64, 1n, outPtr), 0);

  // Malformed .phwasm1 bundle whose Bank1Elements + Bank2Elements exceeds NumberOfTableElements must return status 7
  const validBundle = new Uint8Array(
    fs.readFileSync(
      path.join(WASM_ASSETS_DIR, "fixtures", "HologramXsmrxFastRange.phwasm")
    )
  );
  const forged = new Uint8Array(validBundle);
  // Bank1Elements is at byte offset 40 in PH_WASM_BUNDLE_HEADER
  new DataView(forged.buffer).setUint32(40, 999999, true);
  const forgedPtr = E.PhWasmAlloc(forged.byteLength, 16);
  new Uint8Array(mem.buffer, forgedPtr, forged.byteLength).set(forged);
  assert.equal(E.PhWasmLoadBundle(forgedPtr, forged.byteLength, outPtr, 0), 7);

  // PhWasmBuildChm01FromSeeds must reject out-of-bounds RX Seed3Byte1 (< HashShift)
  assert.equal(
    E.PhWasmBuildChm01FromSeeds(zeroPtr + 4, 7, 4, 2, 0, 3, 5, 0x00000001, 0, 0, outPtr),
    1
  );
});

test("Full benchmark suite with AOT fixture, baselines, CSV & Markdown export", async () => {
  const { coreBytes, aotBytes, manifest } = loadEngineSyncParts();
  const engine = await PerfectHashWasmEngine.create({
    coreWasmSource: coreBytes,
    aotWasmSource: aotBytes,
    aotManifest: manifest,
  });
  const hwKeys = new Uint8Array(
    fs.readFileSync(path.join(REPO_ROOT, "keys", "HologramWorld-31016.keys"))
  );

  const report = await engine.runBenchmarkSuite({
    datasetId: "hologram-31016",
    datasetLabel: "HologramWorld-31016",
    rawKeyBytes: hwKeys,
    keyBits: 32,
    hashFunctionId: 5,
    layoutId: "fastrange",
    presetId: "quick",
    mode: "both",
  });

  const tierIds = report.results.map((r) => r.id);
  for (const expected of [
    "aot_c_wasm",
    "rawdog_wasm_simd128",
    "rawdog_wasm_scalar",
    "generic_wasm_chm01",
    "compact_pilot_wasm",
    "baseline_wasm_flathash",
    "baseline_wasm_bsearch",
    "baseline_js_map",
  ]) {
    assert.ok(tierIds.includes(expected), `Missing tier ${expected}`);
  }

  // Verify exact 19-column perfecthash-benchmarks CSV output
  const csv = formatLeaderboardCsv(report, {
    deviceName: "iPad Pro M4",
    os: "iPadOS",
  });
  const lines = csv.trim().split("\n");
  assert.equal(lines[0].split(",").length, 19);
  assert.equal(lines.length, 1 + report.results.length * 2);

  const md = formatMarkdownSummary(report, {
    deviceName: "iPad Pro M4",
    browserEngine: "Safari (WebKit)",
  });
  assert.match(md, /iPad Pro M4/);
  assert.match(md, /RawDog SIMD128/);

  // Verify parseKeysOrBundle on text & .phwasm bundle
  const txtParsed = parseKeysOrBundle(
    new TextEncoder().encode("# sample keys\n0x10, 0x20\n48 // comment\n64\n"),
    { fileName: "sample.txt" }
  );
  assert.equal(txtParsed.kind, "keys");
  assert.equal(txtParsed.count, 4);
  assert.equal(txtParsed.keyBits, 32);

  const bundleBytes = new Uint8Array(
    fs.readFileSync(
      path.join(WASM_ASSETS_DIR, "fixtures", "HologramXsmrxFastRange.phwasm")
    )
  );
  const bParsed = parseKeysOrBundle(bundleBytes, {
    fileName: "HologramXsmrxFastRange.phwasm",
  });
  assert.equal(bParsed.kind, "bundle");
  assert.equal(bParsed.count, 31016);
  const hdr = inspectBundleHeader(bundleBytes);
  assert.equal(hdr.hashName, "XorShiftMultiplyRX");

  // Loaded ClassicPow2 bundle must report ClassicPow2 & MultiplyShiftR even if UI config passed fastrange / hash 6
  const classicBundle = new Uint8Array(
    fs.readFileSync(
      path.join(WASM_ASSETS_DIR, "fixtures", "HologramMsrClassic.phwasm")
    )
  );
  const bundleReport = await engine.runBenchmarkSuite({
    datasetId: "hologram-31016",
    datasetLabel: "HologramMsrClassic.phwasm",
    bundleBytes: classicBundle,
    rawKeyBytes: hwKeys,
    hashFunctionId: 6,
    layoutId: "fastrange",
    presetId: "quick",
    enableBaselines: false,
    mode: "throughput",
  });
  assert.equal(bundleReport.dataset.keysVerified, true);
  assert.equal(bundleReport.configuration.layoutName, "ClassicPow2");
  assert.equal(bundleReport.configuration.hashFunctionName, "MultiplyShiftR");
  assert.equal(bundleReport.results[0].graph, "ClassicPow2");
  assert.equal(bundleReport.results[0].hash, "MultiplyShiftR");
});
