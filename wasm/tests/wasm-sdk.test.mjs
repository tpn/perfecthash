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
  BENCHMARK_PRESETS,
  BUNDLED_DATASETS,
  HASH_CATALOG,
  LAYOUT_CATALOG,
  PerfectHashWasmEngine,
  compileRawDogWasmJit,
  defaultMaxSolveAttemptsForHash,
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
  // Note: rawdog_wasm_simd128 is throughput-only (latency is 1-wide serial).
  const csv = formatLeaderboardCsv(report, {
    deviceName: "iPad Pro M4",
    os: "iPadOS",
  });
  const lines = csv.trim().split("\n");
  assert.equal(lines[0].split(",").length, 19);
  const expectedCsvRows = report.results.reduce(
    (acc, r) => acc + (r.throughput ? 1 : 0) + (r.latency ? 1 : 0),
    0
  );
  assert.equal(lines.length, 1 + expectedCsvRows);
  // HologramWorld Assigned16 Chm01 rows must export bits=16 in column 5
  const rawdogCsvLine = lines.find((l) => l.includes(",RawDog_WASM_SIMD128,"));
  assert.ok(rawdogCsvLine);
  assert.equal(rawdogCsvLine.split(",")[5], "16");

  const md = formatMarkdownSummary(report, {
    deviceName: "iPad Pro M4",
    browserEngine: "Safari (WebKit)",
  });
  assert.match(md, /iPad Pro M4/);
  assert.match(md, /RawDog SIMD128/);
  assert.match(md, /Best \(ns\/key\)/);
  assert.ok(report.results[0].throughput.peakMkeysPerSec >= report.results[0].throughput.mkeysPerSec);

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

test("Hardened PhWasmLoadBundle rejects forged headers & keyless re-export clears flag", async () => {
  const { coreBytes } = loadEngineSyncParts();
  const engine = await PerfectHashWasmEngine.create({ coreWasmSource: coreBytes });
  const E = engine.E;
  const mem = engine.memory;
  const outPtr = E.PhWasmAlloc(8, 8);
  const outKeysPtr = E.PhWasmAlloc(8, 8);

  // Solve a small bipartite power-of-two table with embedded keys
  const keys = new Uint32Array([11, 22, 33, 44, 55, 66, 77, 88]);
  const kPtr = E.PhWasmAlloc(keys.byteLength, 16);
  new Uint8Array(mem.buffer, kPtr, keys.byteLength).set(new Uint8Array(keys.buffer));
  assert.equal(E.PhWasmSolveChm01(kPtr, keys.length, 4, 2, 1, 128, 9n, outPtr), 0);
  const descPtr = new DataView(mem.buffer).getUint32(outPtr, true);

  const bSize = E.PhWasmExportBundleSize(descPtr, 1);
  const bPtr = E.PhWasmAlloc(bSize, 16);
  const wPtr = E.PhWasmAlloc(4, 8);
  assert.equal(E.PhWasmExportBundle(descPtr, kPtr, 1, bPtr, bSize, wPtr), 0);
  const validWithKeys = new Uint8Array(mem.buffer, bPtr, bSize).slice();

  function tryLoadForged(mutator) {
    const copy = validWithKeys.slice();
    mutator(new DataView(copy.buffer), copy);
    const ptr = E.PhWasmAlloc(copy.byteLength, 16);
    new Uint8Array(mem.buffer, ptr, copy.byteLength).set(copy);
    return E.PhWasmLoadBundle(ptr, copy.byteLength, outPtr, outKeysPtr);
  }

  // 1. IndexMask overflow (0xfffffffd) -> status 7
  assert.equal(
    tryLoadForged((dv) => dv.setUint32(52, 0xfffffffd, true)),
    7
  );
  // 2. Clear PH_WASM_FLAG_ASSIGNED16 (bit 0x4) while AssignedElementSizeInBytes == 2 -> status 7
  assert.equal(
    tryLoadForged((dv) => dv.setUint32(16, dv.getUint32(16, true) & ~4, true)),
    7
  );
  // 3. Truncated KeysPayloadBytes (4 bytes for 8 keys) -> status 7
  assert.equal(
    tryLoadForged((dv) => dv.setUint32(132, 4, true)),
    7
  );
  // 4. Forged bipartite pow2 Bank1Elements (99999999) -> status 7
  assert.equal(
    tryLoadForged((dv) => dv.setUint32(40, 99999999, true)),
    7
  );
  // 5. Forged 64-bit DownsizeBitmap with popcount > 32 -> status 7
  assert.equal(
    tryLoadForged((dv) => {
      dv.setUint32(24, 8, true); // OriginalKeySizeInBytes = 8
      dv.setUint32(16, dv.getUint32(16, true) & ~0x10, true);
      dv.setUint32(132, 0, true);
      dv.setBigUint64(80, 0x1ffffffffn, true); // 33 bits set
    }),
    7
  );

  // 6. Re-exporting a loaded bundle with IncludeKeys=0 must clear PH_WASM_FLAG_EMBEDDED_KEYS
  const validPtr = E.PhWasmAlloc(validWithKeys.byteLength, 16);
  new Uint8Array(mem.buffer, validPtr, validWithKeys.byteLength).set(validWithKeys);
  assert.equal(
    E.PhWasmLoadBundle(validPtr, validWithKeys.byteLength, outPtr, outKeysPtr),
    0
  );
  const loadedDescPtr = new DataView(mem.buffer).getUint32(outPtr, true);
  const keylessSize = E.PhWasmExportBundleSize(loadedDescPtr, 0);
  const keylessPtr = E.PhWasmAlloc(keylessSize, 16);
  assert.equal(
    E.PhWasmExportBundle(loadedDescPtr, 0, 0, keylessPtr, keylessSize, wPtr),
    0
  );
  const keylessBytes = new Uint8Array(mem.buffer, keylessPtr, keylessSize).slice();
  const keylessHdr = inspectBundleHeader(keylessBytes);
  assert.equal(keylessHdr.keysPayloadBytes, 0);
  assert.equal(keylessHdr.flags & 0x10, 0);
});

test("Covers JIT lookup, >12-run 64-bit downsize, CacheSkew, multi-shard CompactPilot, & parsers", async () => {
  const { coreBytes } = loadEngineSyncParts();
  const engine = await PerfectHashWasmEngine.create({ coreWasmSource: coreBytes });
  const E = engine.E;
  const mem = engine.memory;
  const outPtr = E.PhWasmAlloc(8, 8);

  // 1. 64-bit key set requiring > 12 alternating bit runs (exercises loop fallback in JIT!)
  // One-hot keys at bits 0, 4, 8, ..., 56 force every injective DownsizeBitmap to
  // select all 15 isolated bit positions across both 32-bit halves (>= 15 runs > 12).
  const nAlt = 16;
  const altKeys = new BigUint64Array(nAlt);
  altKeys[0] = 0n;
  for (let b = 0; b < 15; b++) {
    altKeys[b + 1] = 1n << BigInt(b * 4);
  }
  const altPtr = E.PhWasmAlloc(altKeys.byteLength, 16);
  new Uint8Array(mem.buffer, altPtr, altKeys.byteLength).set(
    new Uint8Array(altKeys.buffer)
  );
  assert.equal(E.PhWasmSolveChm01(altPtr, nAlt, 8, 5, 3, 256, 77n, outPtr), 0);
  const altDescPtr = new DataView(mem.buffer).getUint32(outPtr, true);
  const altDesc = readTableDescriptor(mem.buffer, altDescPtr);
  let bitRuns = 0;
  let prevSet = false;
  for (let bit = 0n; bit < 64n; bit++) {
    const isSet = ((altDesc.downsizeBitmap >> bit) & 1n) !== 0n;
    if (isSet && !prevSet) bitRuns++;
    prevSet = isSet;
  }
  assert.ok(bitRuns > 12, `Expected > 12 DownsizeBitmap runs, got ${bitRuns}`);
  const altJit = compileRawDogWasmJit(altDesc, mem);
  for (let i = 0; i < nAlt; i++) {
    assert.equal(
      altJit.exports.lookup(altKeys[i]) >>> 0,
      E.PhWasmLookup64(altDescPtr, altKeys[i]) >>> 0
    );
  }
  const qAltPtr = E.PhWasmAlloc(512 * 8, 16);
  assert.equal(E.PhWasmPrepareQueries64(altPtr, nAlt, 512, 5n, qAltPtr), 0);
  assert.equal(
    altJit.exports.benchLatency(qAltPtr, 511, 256) >>> 0,
    E.PhWasmBenchLatency64(altDescPtr, qAltPtr, 511, 256) >>> 0
  );

  // 2. CacheSkew active at N = 20,000 (bank1 > 16384 triggers bank skew so bank1 != bank2)
  const nSkew = 20000;
  const kSkewPtr = E.PhWasmAlloc(nSkew * 4, 16);
  assert.equal(E.PhWasmGenerateKeys32(1234n, nSkew, 1, kSkewPtr), 0);
  assert.equal(E.PhWasmSolveChm01(kSkewPtr, nSkew, 4, 5, 0xb, 256, 55n, outPtr), 0);
  const skewDescPtr = new DataView(mem.buffer).getUint32(outPtr, true);
  const skewDesc = readTableDescriptor(mem.buffer, skewDescPtr);
  assert.notEqual(skewDesc.bank1Elements, skewDesc.bank2Elements);
  const skewJit = compileRawDogWasmJit(skewDesc, mem);
  const skewView = new Uint32Array(mem.buffer, kSkewPtr, 64);
  for (let i = 0; i < skewView.length; i++) {
    assert.equal(
      skewJit.exports.lookup(skewView[i]) >>> 0,
      E.PhWasmLookup32(skewDescPtr, skewView[i]) >>> 0
    );
  }

  // 3. Multi-shard CompactPilot (N = 270,000 -> NumParts >= 2)
  const nMulti = 270000;
  const kMultiPtr = E.PhWasmAlloc(nMulti * 4, 16);
  assert.equal(E.PhWasmGenerateKeys32(4321n, nMulti, 1, kMultiPtr), 0);
  assert.equal(E.PhWasmSolveCompactPilot(kMultiPtr, nMulti, 4, 64, 91n, outPtr), 0);
  const multiDescPtr = new DataView(mem.buffer).getUint32(outPtr, true);
  assert.equal(E.PhWasmVerifyTable(multiDescPtr, kMultiPtr, nMulti), 0);
  const multiDesc = readTableDescriptor(mem.buffer, multiDescPtr);
  assert.ok(multiDesc.numParts >= 2);

  // 4. Key width filename inference & JSON key parsing
  const raw16B = new Uint8Array(16);
  assert.equal(parseKeysOrBundle(raw16B, { fileName: "Ids164.keys" }).keyBits, 32);
  assert.equal(parseKeysOrBundle(raw16B, { fileName: "Ids-64.keys" }).keyBits, 64);
  assert.equal(
    parseKeysOrBundle(raw16B, { fileName: "Ids-64.keys", keyBits: 32 }).keyBits,
    32
  );
  const jsonParsed = parseKeysOrBundle(
    new TextEncoder().encode(JSON.stringify({ keys: [10, 20, 30, 40] })),
    { fileName: "keys.json" }
  );
  assert.equal(jsonParsed.count, 4);
  assert.equal(jsonParsed.keyBits, 32);

  // 5. Verify per-hash default solve attempts (4096 for MSR/MSRX/Mulshrolate, 512 for XorShift) & no paper labels
  for (const hId of [1, 2, 3, 4]) {
    assert.equal(defaultMaxSolveAttemptsForHash(hId), 4096);
  }
  for (const hId of [5, 6]) {
    assert.equal(defaultMaxSolveAttemptsForHash(hId), 512);
  }
  for (const p of Object.values(BENCHMARK_PRESETS)) {
    assert.doesNotMatch(p.label, /paper/i);
  }
});

test("Every bundled layout pin and all 24 mshtml hash/layout choices verify", async () => {
  const { coreBytes } = loadEngineSyncParts();
  const { E, memory } = await PerfectHashWasmEngine.create({ coreWasmSource: coreBytes });
  const outPtr = E.PhWasmAlloc(8, 8);
  let mshtmlVerified = 0;
  for (const ds of BUNDLED_DATASETS) {
    if (ds.kind !== "bundled_keys") continue;
    const raw = fs.readFileSync(path.join(WASM_ASSETS_DIR, ds.file));
    const kPtr = E.PhWasmAlloc(raw.length, 16);
    new Uint8Array(memory.buffer, kPtr, raw.length).set(raw);
    assert.equal(raw.length, ds.expectedCount * (ds.keyBits / 8));

    let pinsVerified = 0;
    for (const layout of Object.values(LAYOUT_CATALOG)) {
      for (const hash of HASH_CATALOG) {
        const seeds = ds.pinnedSeedsByLayout?.[layout.flags]?.[hash.id];
        if (!seeds && ds.id !== "mshtml-37209") continue;
        const mark = E.PhWasmGetHeapMark();
        const args = [kPtr, ds.expectedCount, ds.keyBits / 8, hash.id, layout.flags];
        const label = `${ds.id} / ${layout.id} / ${hash.name}`;
        if (seeds) assert.equal(seeds.length, 5, label);
        // Mirror the benchmark's default RNG seed for unpinned choices.
        const st = seeds
          ? E.PhWasmBuildChm01FromSeeds(...args, ...seeds, outPtr)
          : E.PhWasmSolveChm01(
              ...args, defaultMaxSolveAttemptsForHash(hash.id), 12345n, outPtr
            );
        assert.equal(st, 0, label);
        const descPtr = new DataView(memory.buffer).getUint32(outPtr, true);
        assert.equal(E.PhWasmVerifyTable(descPtr, kPtr, ds.expectedCount), 0, label);
        E.PhWasmRewindHeap(mark);
        if (seeds) pinsVerified++;
        if (ds.id === "mshtml-37209") mshtmlVerified++;
      }
    }
    // Catch pins filed under a hash or layout outside the catalogs.
    const pins = Object.values(ds.pinnedSeedsByLayout || {}).flatMap(Object.values);
    assert.equal(pinsVerified, pins.length, ds.id);
  }
  assert.equal(mshtmlVerified, 24);
});

test("Pinned FastRange reports supply live code explorer and spec matrix metadata", async () => {
  const { coreBytes, aotBytes, manifest } = loadEngineSyncParts();
  const engine = await PerfectHashWasmEngine.create({
    coreWasmSource: coreBytes,
    aotWasmSource: aotBytes,
    aotManifest: manifest,
  });
  for (const [datasetId, flags, hashId, bank1, bank2] of [
    ["hologram-31016", 3, 4, 32576, 32576],
    ["hologram-31016", 11, 4, 33824, 32576],
    ["mshtml-37209", 3, 1, 39104, 39104],
    ["mshtml-37209", 3, 3, 39104, 39104],
    ["mshtml-37209", 11, 3, 39968, 39104],
  ]) {
    const ds = BUNDLED_DATASETS.find((d) => d.id === datasetId);
    const layout = Object.values(LAYOUT_CATALOG).find((l) => l.flags === flags);
    const hash = HASH_CATALOG.find((h) => h.id === hashId);
    const seeds = ds.pinnedSeedsByLayout[flags][hashId];
    assert.ok(seeds);
    const { dataset, configuration, chmTable } = await engine.runBenchmarkSuite({
      datasetId,
      rawKeyBytes: fs.readFileSync(path.join(WASM_ASSETS_DIR, ds.file)),
      keyBits: ds.keyBits,
      pinnedSeedsByLayout: ds.pinnedSeedsByLayout,
      hashFunctionId: hashId,
      layoutId: layout.id,
      presetId: "quick",
      mode: "throughput",
      enableBaselines: false,
      enableCompactPilot: false,
    });
    assert.equal(dataset.id, datasetId);
    assert.equal(configuration.layoutId, layout.id);
    assert.equal(configuration.layoutName, layout.graphName);
    assert.equal(configuration.hashFunctionId, hashId);
    assert.equal(configuration.maxSolveAttempts, hash.defaultSolveAttempts);
    assert.equal(chmTable.hashName, hash.name);
    assert.equal(chmTable.numberOfKeys, ds.expectedCount);
    assert.equal(chmTable.bank1Elements, bank1);
    assert.equal(chmTable.bank2Elements, bank2);
    assert.equal(chmTable.numberOfTableElements, bank1 + bank2);
    assert.equal(chmTable.assignedElementBytes, 2);
    assert.equal(chmTable.solveAttempts, 1);
    assert.deepEqual(chmTable.seeds, seeds);
  }
});
