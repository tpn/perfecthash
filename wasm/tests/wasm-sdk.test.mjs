// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// End-to-end Node.js test suite for the freestanding PerfectHash WASM runtime,
// dynamic RawDog-WASM bytecode JIT (Scalar & SIMD128), AOT canonical fixtures,
// key/bundle parsers, and leaderboard exporters.

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  BENCHMARK_PRESETS,
  BUNDLED_DATASETS,
  EMPIRICAL_SOLVE_OBSERVATIONS,
  HASH_CATALOG,
  LAYOUT_CATALOG,
  PH_WASM_FLAGS,
  PerfectHashWasmEngine,
  attemptsForTargetConfidence,
  compileRawDogWasmJit,
  defaultMaxSolveAttemptsForHash,
  evaluateSolveBudgetPolicy,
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
  const slotsPtr = E.PhWasmAlloc(qCount * 4, 16);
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

      assert.equal(jit.exports.indexManySimd128(qPtr, qCount, slotsPtr), qCount);
      const queries = new Uint32Array(mem.buffer, qPtr, qCount);
      const slots = new Uint32Array(mem.buffer, slotsPtr, qCount);
      for (let i = 0; i < qCount; i++) {
        assert.equal(slots[i], E.PhWasmLookup32(descPtr, queries[i]) >>> 0,
          `SIMD128 slot mismatch: ${h.name} ${layout.id} query ${i}`);
      }

      const cLat = E.PhWasmBenchLatency32(descPtr, qPtr, 1023, 512) >>> 0;
      const jLat = jit.exports.benchLatency(qPtr, 1023, 512) >>> 0;
      assert.equal(jLat, cLat, `Latency mismatch: ${h.name} ${layout.id}`);

      E.PhWasmRewindHeap(mark);
    }
  }
});

test("C and C++ callers agree with the WASM core on flag bits and calls", () => {
  // Reuse the build tool's compiler and linker discovery, including overrides.
  const python = process.platform === "win32" ? "python" : "python3";
  const tools = JSON.parse(execFileSync(python, ["-c", [
    "import json, sys",
    "sys.path.insert(0, sys.argv[1])",
    "from perfecthash.dev.wasm_build import discover_toolchain",
    "print(json.dumps(discover_toolchain()))",
  ].join("\n"), path.join(REPO_ROOT, "python")]));
  const [ld, ...ldArgs] = tools.wasm_ld_cmd;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ph-wasm-flags-"));
  const common = [
    "--target=wasm32-unknown-unknown", "-O2", "-mbulk-memory", "-nostdlib",
    "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-I", path.join(REPO_ROOT, "include"),
  ];
  const source = `
#include <PerfectHash/PerfectHashWasm.h>

#ifdef __cplusplus
extern "C"
#endif
PH_WASM_EXPORT(CheckFlags)
uint32_t
CheckFlags(
    _In_ uint32_t Word
    )
{
    PH_WASM_FLAGS Flags = {0};
    uint32_t Actual;
    int Valid;

    Valid = (Word < 256u);
    Flags.AsULong = Word;
    if (IsValidPhWasmFlags(&Flags) != Valid) {
        return 0;
    }
    Flags.AsLong = (int32_t)Word;
    if (IsValidPhWasmFlags(&Flags) != Valid) {
        return 0;
    }

    Flags.AsULong = 0u;
    Flags.Bipartite = (Word >> 0) & 1u;
    Flags.FastRange = (Word >> 1) & 1u;
    Flags.Assigned16 = (Word >> 2) & 1u;
    Flags.CacheSkew = (Word >> 3) & 1u;
    Flags.EmbeddedKeys = (Word >> 4) & 1u;
    Flags.Keys64Bit = (Word >> 5) & 1u;
    Flags.KeysDownsized = (Word >> 6) & 1u;
    Flags.DisableOdd = (Word >> 7) & 1u;
    Flags.Unused = Word >> 8;
    __builtin_memcpy(&Actual, &Flags, sizeof(Actual));
    return Actual == Word && IsValidPhWasmFlags(&Flags) == Valid;
}

#ifdef __cplusplus
extern "C"
#endif
PH_WASM_EXPORT(CheckCalls)
uint32_t
CheckCalls(
    _Out_writes_(3) PH_WASM_TABLE_DESCRIPTOR **Out
    )
{
    const uint32_t Keys[] = {0, 11, 22, 33, 44, 55, 66, 77};
    PH_WASM_FLAGS Flags = {0};
    PCPH_WASM_TABLE_DESCRIPTOR Table;

    //
    // Exercise the C exports and C++ adapters through typed pointers.
    //

    __typeof__(&PhWasmSolveChm01) volatile Solve = &PhWasmSolveChm01;
    __typeof__(&PhWasmBuildChm01FromSeeds) volatile Build =
        &PhWasmBuildChm01FromSeeds;
    __typeof__(&PhWasmBuildChm01FromSeedsEx) volatile BuildEx =
        &PhWasmBuildChm01FromSeedsEx;

    Flags.CacheSkew = 1;
    Flags.DisableOdd = 1;
    if (Solve(Keys, 8, 4, 2, Flags, 128, 9, Out)) {
        return 1;
    }
    Table = *Out;
    if (Build(
            Keys, 8, 4, 2, Flags, Table->Seed1, Table->Seed2,
            Table->Seed3, Table->Seed4, Table->Seed5, Out + 1)) {
        return 2;
    }
    return BuildEx(
        Keys, 8, 4, 2, Flags, Table->Bank1Elements, Table->Bank2Elements,
        Table->Seed1, Table->Seed2, Table->Seed3, Table->Seed4, Table->Seed5,
        Out + 2
    );
}
`;
  try {
    const core = path.join(REPO_ROOT, "src", "PerfectHashWasm", "PerfectHashWasmCore.c");
    const coreObj = path.join(dir, "core.o");
    const callerObj = path.join(dir, "caller.o");
    const module = path.join(dir, "check.wasm");
    execFileSync(tools.clang, [...common, "-std=c11", "-c", core, "-o", coreObj]);
    for (const std of ["c99", "c11", "c++17"]) {
      const language = std === "c++17" ? "c++" : "c";
      const strict = language === "c++" ? "-pedantic-errors" : "-Werror=declaration-after-statement";
      execFileSync(tools.clang, [
        ...common, "-x", language, `-std=${std}`, strict, "-c", "-", "-o", callerObj,
      ], { input: source });
      execFileSync(ld, [...ldArgs, "--no-entry", coreObj, callerObj, "-o", module]);
      const bytes = fs.readFileSync(module);
      const E = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
      for (let word = 0; word < 256; word++) assert.equal(E.CheckFlags(word), 1);
      for (let bit = 8; bit < 32; bit++) assert.equal(E.CheckFlags(1 << bit), 1);
      const out = E.PhWasmAlloc(12, 4);
      assert.equal(E.CheckCalls(out), 0, std);
      for (const table of new Uint32Array(E.memory.buffer, out, 3)) {
        assert.equal(readTableDescriptor(E.memory.buffer, table).flags, 0x8f, std);
      }
    }
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("All three Chm01 exports take the flag word directly as an i32", async () => {
  const { coreBytes } = loadEngineSyncParts();
  const { E, memory } = await PerfectHashWasmEngine.create({ coreWasmSource: coreBytes });
  const keys = new Uint32Array([0, 11, 22, 33, 44, 55, 66, 77]);
  const ptr = E.PhWasmAlloc(keys.byteLength, 16);
  new Uint32Array(memory.buffer, ptr, keys.length).set(keys);
  const out = E.PhWasmAlloc(4, 4);
  const args = [ptr, keys.length, 4, 2];
  const flags = PH_WASM_FLAGS.CacheSkew | PH_WASM_FLAGS.DisableOdd;

  // CacheSkew implies FastRange and Bipartite. The core also sets Assigned16.
  function checkTable(status) {
    assert.equal(status, 0);
    const table = new DataView(memory.buffer).getUint32(out, true);
    assert.equal(E.PhWasmVerifyTable(table, ptr, keys.length), 0);
    const desc = readTableDescriptor(memory.buffer, table);
    assert.equal(desc.flags, 0x8f);
    return desc;
  }

  // Derive metadata from the keys and table even if the caller supplies it.
  const metadata = PH_WASM_FLAGS.Assigned16 | PH_WASM_FLAGS.EmbeddedKeys |
    PH_WASM_FLAGS.Keys64Bit | PH_WASM_FLAGS.KeysDownsized;
  const d = checkTable(E.PhWasmSolveChm01(...args, flags | metadata, 128, 9n, out));
  const seeds = [d.seed1, d.seed2, d.seed3, d.seed4, d.seed5];
  const banks = [d.bank1Elements, d.bank2Elements];
  checkTable(E.PhWasmBuildChm01FromSeeds(...args, flags, ...seeds, out));
  checkTable(E.PhWasmBuildChm01FromSeedsEx(...args, flags, ...banks, ...seeds, out));

  for (const invalid of [flags | 0x100, flags | 0x80000000]) {
    for (const call of [
      () => E.PhWasmSolveChm01(...args, invalid, 128, 9n, out),
      () => E.PhWasmBuildChm01FromSeeds(...args, invalid, ...seeds, out),
      () => E.PhWasmBuildChm01FromSeedsEx(...args, invalid, ...banks, ...seeds, out),
    ]) {
      const mark = E.PhWasmGetHeapMark();
      new DataView(memory.buffer).setUint32(out, 0xffffffff, true);
      assert.equal(call(), 1);
      assert.equal(new DataView(memory.buffer).getUint32(out, true), 0);
      assert.equal(E.PhWasmGetHeapMark(), mark);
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
  assert.equal(chmDesc.flags, 0x67);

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
  assert.equal(pilotDesc.flags, PH_WASM_FLAGS.Keys64Bit);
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

  const generic = report.results.find(row => row.id === "generic_wasm_chm01");
  assert.ok(Number.isFinite(generic.latency.medianNsPerLookup));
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

test("text comments end at the first delimiter even with a lone CR", () => {
  const parse = (input) => parseKeysOrBundle(input, { fileName: "x.txt" });
  const encoder = new TextEncoder();
  const parsed = parse(encoder.encode("1 # ignored // 3\r\n2 // ignored # 4"));
  assert.deepEqual(new Uint32Array(parsed.rawBytes.buffer), new Uint32Array([1, 2]));
  const input = encoder.encode("#".repeat(16384) + "\r0");
  const elapsed = [];
  for (let i = 0; i < 3; i++) {
    const start = performance.now();
    const result = parse(input);
    elapsed.push(performance.now() - start);
    assert.deepEqual(new Uint32Array(result.rawBytes.buffer), new Uint32Array([0]));
  }
  assert.ok(Math.min(...elapsed) < 25, `Slow comment parsing: ${elapsed} ms`);
});

test("keyless bundles reject impossible geometry before allocating probes", async () => {
  const { coreBytes } = loadEngineSyncParts();
  const engine = await PerfectHashWasmEngine.create({ coreWasmSource: coreBytes });
  const { E, memory } = engine;
  // A 136-byte header followed by two 32-bit FastRange assignments.
  const bundleBytes = new Uint8Array(144);
  const header = new DataView(bundleBytes.buffer);
  const fields = [0x31574850, 1, 1, 5, 3, 4, 4, 4, 1, 2, 1, 1, 0, 0xffffffff];
  fields.forEach((v, i) => header.setUint32(4 * i, v, true));
  header.setUint32(128, 8, true);
  function load() {
    engine.reset();
    const ptr = E.PhWasmAlloc(bundleBytes.length, 16);
    const out = E.PhWasmAlloc(8, 8);
    new Uint8Array(memory.buffer, ptr, bundleBytes.length).set(bundleBytes);
    return E.PhWasmLoadBundle(ptr, bundleBytes.length, out, out + 4);
  }
  assert.equal(load(), 0);
  for (const width of [4, 8]) {
    header.setUint32(24, width, true);
    for (const n of [2, 0x80000000 / width, 0x100000000 / width + 1]) {
      header.setUint32(32, n, true);
      assert.equal(load(), 7);
      assert.throws(() => inspectBundleHeader(bundleBytes), /geometry|key count/);
      await assert.rejects(engine.runBenchmarkSuite({ bundleBytes }), /geometry|key count/);
      assert.equal(E.PhWasmGetHeapUsedBytes(), 0);
    }
    header.setUint32(32, 1, true);
    for (const size of [0, width - 1, width + 1]) {
      const rawKeyBytes = new Uint8Array(size);
      await assert.rejects(engine.runBenchmarkSuite({ bundleBytes, rawKeyBytes }), /byte length/);
      assert.equal(E.PhWasmGetHeapUsedBytes(), 0);
    }
    const generate = width === 4 ? E.PhWasmGenerateKeys32 : E.PhWasmGenerateKeys64;
    const ptr = E.PhWasmAlloc(width, 16);
    assert.equal(generate(1n, 1, 0, ptr), 0);
    const before = memory.buffer.slice(ptr, ptr + width);
    for (const n of [2, 0x100000000 / width + 1]) {
      assert.equal(generate(1n, n, 0, ptr), 1);
    }
    assert.deepEqual(memory.buffer.slice(ptr, ptr + width), before);
    assert.equal(generate(1n, 1, 0, 0xfffffff8), 1);
  }

  // A native producer may use asymmetric banks. Two edges can span three vertices.
  header.setUint32(24, 4, true);
  header.setUint32(16, 7, true);
  header.setUint32(28, 2, true);
  header.setUint32(32, 2, true);
  header.setUint32(36, 3, true);
  header.setUint32(44, 2, true);
  header.setUint32(52, 0xffff, true);
  assert.equal(load(), 0);
  assert.equal(inspectBundleHeader(bundleBytes).numberOfKeys, 2);

  // A single CompactPilot bucket cannot contain 65 keys, even with 65 slots.
  header.setUint32(8, 2, true);
  header.setUint32(16, 0, true);
  header.setUint32(32, 65, true);
  header.setUint32(36, 1, true);
  header.setUint32(96, 1, true);
  header.setUint32(100, 1, true);
  header.setUint32(104, 65, true);
  assert.equal(load(), 7);
  assert.throws(() => inspectBundleHeader(bundleBytes), /CompactPilot table geometry/);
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

  // Stored Chm01 layouts need the implied bank bits. Exercise both
  // dependencies and both ends of the unused field on load and export.
  const flags = new DataView(validWithKeys.buffer).getUint32(16, true);
  assert.equal(flags, 0x15);
  const original = new DataView(mem.buffer).getUint32(descPtr + 8, true);
  for (const invalid of [
    flags | PH_WASM_FLAGS.CacheSkew,
    (flags | PH_WASM_FLAGS.FastRange) & ~PH_WASM_FLAGS.Bipartite,
    flags | 0x100,
    flags | 0x80000000,
  ]) {
    assert.equal(tryLoadForged((dv) => dv.setUint32(16, invalid, true)), 7);
    const view = new DataView(mem.buffer);
    view.setUint32(descPtr + 8, invalid & ~PH_WASM_FLAGS.EmbeddedKeys, true);
    assert.equal(E.PhWasmExportBundleSize(descPtr, 1), 0);
    view.setUint32(wPtr, 0xffffffff, true);
    assert.equal(E.PhWasmExportBundle(descPtr, kPtr, 1, bPtr, bSize, wPtr), 1);
    assert.equal(view.getUint32(wPtr, true), 0);
  }

  new DataView(mem.buffer).setUint32(descPtr + 8, original, true);
  assert.equal(E.PhWasmExportBundleSize(descPtr, 1), bSize);

  // 1. IndexMask overflow (0xfffffffd) -> status 7
  assert.equal(
    tryLoadForged((dv) => dv.setUint32(52, 0xfffffffd, true)),
    7
  );
  // 2. Clear Assigned16 (bit 0x4) while AssignedElementSizeInBytes == 2 -> status 7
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

  // 6. Re-exporting a loaded bundle with IncludeKeys=0 must clear EmbeddedKeys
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

  // Embedded keys take precedence over a separate raw input.
  const report = await engine.runBenchmarkSuite({
    bundleBytes: validWithKeys,
    rawKeyBytes: new Uint8Array(1),
    presetId: "quick",
    enableBaselines: false,
    enableCompactPilot: false,
    mode: "throughput",
  });
  assert.equal(report.dataset.keysVerified, true);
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

test("Every bundled layout pin (all 42 across 7 datasets) and all 48 PE hash/layout choices verify", async () => {
  const { coreBytes } = loadEngineSyncParts();
  const { E, memory } = await PerfectHashWasmEngine.create({ coreWasmSource: coreBytes });
  let totalPinsVerified = 0;
  let peCellsVerified = 0;

  // Reject malformed bank overrides on PhWasmBuildChm01FromSeedsEx
  E.PhWasmResetHeap();
  const tinyKeys = new Uint32Array([11, 22, 33, 44, 55, 66, 77, 88]);
  const tinyPtr = E.PhWasmAlloc(tinyKeys.byteLength, 16);
  new Uint8Array(memory.buffer, tinyPtr, tinyKeys.byteLength).set(
    new Uint8Array(tinyKeys.buffer)
  );
  const tinyOut = E.PhWasmAlloc(8, 8);
  // Undersized FastRange bank (< NumberOfKeys) -> status 1 (InvalidArg)
  assert.equal(
    E.PhWasmBuildChm01FromSeedsEx(tinyPtr, 8, 4, 2, 3, 4, 16, 3, 5, 0, 0, 0, tinyOut),
    1
  );
  // Non-power-of-two BipartitePow2 bank -> status 1 (InvalidArg)
  assert.equal(
    E.PhWasmBuildChm01FromSeedsEx(tinyPtr, 8, 4, 2, 1, 24, 24, 3, 5, 28, 0, 0, tinyOut),
    1
  );

  for (const ds of BUNDLED_DATASETS) {
    if (ds.pilotOnly) continue;
    E.PhWasmResetHeap();
    const outPtr = E.PhWasmAlloc(8, 8);
    const n = ds.expectedCount || ds.count;
    const keyBytes = ds.keyBits / 8;
    let rawBytes = null;
    if (ds.kind === "bundled_keys") {
      rawBytes = fs.readFileSync(path.join(WASM_ASSETS_DIR, ds.file));
      assert.equal(rawBytes.length, n * keyBytes);
    }

    let pinsVerified = 0;
    for (const layout of Object.values(LAYOUT_CATALOG)) {
      const layoutMark = E.PhWasmGetHeapMark();
      const kPtr = E.PhWasmAlloc(n * keyBytes, 16);
      if (rawBytes) {
        new Uint8Array(memory.buffer, kPtr, rawBytes.length).set(rawBytes);
      } else if (keyBytes === 4) {
        assert.equal(
          E.PhWasmGenerateKeys32(ds.seed, n, layout.flags !== 0 ? 1 : 0, kPtr),
          0
        );
      } else {
        assert.equal(
          E.PhWasmGenerateKeys64(ds.seed, n, ds.downsizeFriendly ? 1 : 0, kPtr),
          0
        );
      }

      for (const hash of HASH_CATALOG) {
        const seeds = ds.pinnedSeedsByLayout?.[layout.flags]?.[hash.id];
        const bankOverride =
          ds.pinnedBankOverridesByLayout?.[layout.flags]?.[hash.id] || null;
        if (!seeds && ds.kind !== "bundled_keys") continue;

        const mark = E.PhWasmGetHeapMark();
        const args = [kPtr, n, keyBytes, hash.id, layout.flags];
        const label = `${ds.id} / ${layout.id} / ${hash.name}`;
        if (seeds) assert.equal(seeds.length, 5, label);

        const st = seeds
          ? bankOverride
            ? E.PhWasmBuildChm01FromSeedsEx(
                ...args,
                bankOverride[0],
                bankOverride[1],
                ...seeds,
                outPtr
              )
            : E.PhWasmBuildChm01FromSeeds(...args, ...seeds, outPtr)
          : E.PhWasmSolveChm01(
              ...args,
              defaultMaxSolveAttemptsForHash(hash.id),
              12345n,
              outPtr
            );
        assert.equal(st, 0, label);
        const descPtr = new DataView(memory.buffer).getUint32(outPtr, true);
        assert.equal(E.PhWasmVerifyTable(descPtr, kPtr, n), 0, label);
        if (bankOverride) {
          const desc = readTableDescriptor(memory.buffer, descPtr);
          assert.equal(desc.bank1Elements, bankOverride[0], label);
          assert.equal(desc.bank2Elements, bankOverride[1], label);
        }
        E.PhWasmRewindHeap(mark);
        if (seeds) {
          pinsVerified++;
          totalPinsVerified++;
        }
        if (ds.kind === "bundled_keys") {
          peCellsVerified++;
        }
      }
      E.PhWasmRewindHeap(layoutMark);
    }
    const pins = Object.values(ds.pinnedSeedsByLayout || {}).flatMap(Object.values);
    assert.equal(pinsVerified, pins.length, ds.id);
  }
  assert.equal(totalPinsVerified, 42);
  assert.equal(peCellsVerified, 48);
});

test("All 840 bundled (dataset, layout, hash, budget) combinations satisfy 99% solve or fixed-seed coverage", async () => {
  const budgets = [128, 256, 512, 2048, 4096];
  const chmDatasets = BUNDLED_DATASETS.filter((d) => !d.pilotOnly);
  assert.equal(chmDatasets.length, 7);

  let checkedCombos = 0;
  for (const ds of chmDatasets) {
    assert.ok(EMPIRICAL_SOLVE_OBSERVATIONS[ds.id], `Missing observations for ${ds.id}`);
    for (const layout of Object.values(LAYOUT_CATALOG)) {
      for (const hash of HASH_CATALOG) {
        for (const budget of budgets) {
          const pol = evaluateSolveBudgetPolicy({
            datasetId: ds.id,
            layoutId: layout.id,
            hashFunctionId: hash.id,
            maxSolveAttempts: budget,
          });
          assert.equal(pol.pilotOnly, false);
          assert.ok(pol.pctPerTry > 0);
          assert.equal(
            pol.attemptsFor99,
            attemptsForTargetConfidence(pol.pctPerTry, 0.99)
          );
          if (pol.unlikelyWithinBudget) {
            assert.equal(
              pol.useFixedSeed,
              true,
              `Combo ${ds.id}/${layout.id}/${hash.name}@${budget} (<99%, N99=${pol.attemptsFor99}) lacks fixed seed!`
            );
            assert.ok(Array.isArray(pol.pinnedSeeds));
          } else {
            assert.equal(pol.useFixedSeed, false);
            assert.ok(pol.probWithinBudgetPct >= 99 - 1e-6);
          }
          checkedCombos++;
        }
      }
    }
  }
  assert.equal(checkedCombos, 840);

  // Verify end-to-end runtime benchmarking on HologramWorld + FastRangeSkew + MultiplyShiftRX (0.01%/try -> 46,050 attempts @99%)
  const { coreBytes, aotBytes, manifest } = loadEngineSyncParts();
  const engine = await PerfectHashWasmEngine.create({
    coreWasmSource: coreBytes,
    aotWasmSource: aotBytes,
    aotManifest: manifest,
  });
  const hwDs = BUNDLED_DATASETS.find((d) => d.id === "hologram-31016");
  const hwSkewMsrx = await engine.runBenchmarkSuite({
    datasetId: "hologram-31016",
    rawKeyBytes: fs.readFileSync(path.join(WASM_ASSETS_DIR, hwDs.file)),
    keyBits: 32,
    hashFunctionId: 2,
    layoutId: "fastrange_skew",
    maxSolveAttempts: 4096,
    presetId: "quick",
    mode: "both",
    enableBaselines: false,
  });
  assert.equal(hwSkewMsrx.configuration.chmSkippedReason, null);
  assert.equal(hwSkewMsrx.configuration.usedFixedSeed, true);
  assert.equal(hwSkewMsrx.configuration.solvePolicy.pctPerTry, 0.01);
  assert.equal(hwSkewMsrx.configuration.solvePolicy.attemptsFor99, 46050);
  assert.equal(hwSkewMsrx.chmTable.resized2x, true);
  assert.equal(hwSkewMsrx.chmTable.bank1Elements, 66592);
  assert.equal(hwSkewMsrx.chmTable.bank2Elements, 65152);
  assert.equal(hwSkewMsrx.chmTable.assignedElementBytes, 2);
  assert.ok(hwSkewMsrx.results.some((r) => r.id === "rawdog_wasm_simd128" && r.usedFixedSeed));
  assert.ok(hwSkewMsrx.results.some((r) => r.id === "rawdog_wasm_scalar" && r.usedFixedSeed));

  // Verify dynamic budget crossover on synth-131k-u32 + classic + MultiplyShiftR (0.92%/try -> 499 attempts @99%)
  const lowBudgetRep = await engine.runBenchmarkSuite({
    datasetId: "synth-131k-u32",
    keyBits: 32,
    syntheticCount: 131072,
    syntheticSeed: String(0x2026122400020000n),
    hashFunctionId: 1,
    layoutId: "classic",
    maxSolveAttempts: 128,
    presetId: "quick",
    mode: "throughput",
    enableBaselines: false,
    enableCompactPilot: false,
  });
  assert.equal(lowBudgetRep.configuration.usedFixedSeed, true);
  assert.equal(lowBudgetRep.configuration.solvePolicy.attemptsFor99, 499);
  assert.equal(lowBudgetRep.chmTable.solveAttempts, 1);

  const highBudgetRep = await engine.runBenchmarkSuite({
    datasetId: "synth-131k-u32",
    keyBits: 32,
    syntheticCount: 131072,
    syntheticSeed: String(0x2026122400020000n),
    hashFunctionId: 1,
    layoutId: "classic",
    maxSolveAttempts: 512,
    presetId: "quick",
    mode: "throughput",
    enableBaselines: false,
    enableCompactPilot: false,
  });
  assert.equal(highBudgetRep.configuration.usedFixedSeed, false);
  assert.equal(highBudgetRep.chmTable.solveAttempts, 147);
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

test("worker checks the sender and every benchmark asset URL", async (t) => {
  const location = new URL("https://example.org/guide/wasm/benchmark-worker.mjs");
  const replies = [];
  const requests = [];
  let receive;
  globalThis.self = {
    location,
    addEventListener(type, handler) {
      assert.equal(type, "message");
      receive = handler;
    },
    postMessage(message) { replies.push(message); },
  };
  t.after(() => { delete globalThis.self; });
  t.mock.method(globalThis, "fetch", async (url, options) => {
    requests.push([url, options.mode]);
    return new Response(url.endsWith(".json") ? '{"tables":[]}' : "keys");
  });
  t.mock.method(PerfectHashWasmEngine, "create", async (options) => ({
    E: { PhWasmGetAbiVersion: () => 1 },
    aotManifest: options.aotManifest,
    runBenchmarkSuite: ({ rawKeyBytes }) => new TextDecoder().decode(rawKeyBytes),
  }));
  await import("../js/benchmark-worker.mjs");
  const init = {
    coreWasmUrl: "perfecthash-core.wasm",
    aotWasmUrl: "perfecthash-aot-fixtures.wasm",
    aotManifestUrl: "fixtures/manifest.json",
  };
  const send = (type, payload, origin = "") =>
    receive({ origin, data: { id: 1, type, payload } });
  await send("init", init, "https://other.example");
  assert.deepEqual(replies, []);
  for (const key of Object.keys(init)) {
    await send("init", { ...init, [key]: "//other.example/x" });
    assert.equal(replies.at(-1).type, "error");
  }
  assert.deepEqual(requests, []);
  await send("init", init, location.origin);
  assert.equal(replies.at(-1).type, "ready");
  const run = (bundledFileUrl) => send("runSuite", { config: { bundledFileUrl } });
  for (const url of ["http://example.org/x", "https://example.org:81/x",
                     "blob:https://example.org/id", "data:,x", "file:///x"]) {
    await run(url);
    assert.equal(replies.at(-1).type, "error");
  }
  await run("/guide/wasm/fixtures/inputs.keys");
  assert.equal(replies.at(-1).payload, "keys");
  assert.deepEqual(requests.sort(), [...Object.values(init), "fixtures/inputs.keys"]
    .map((path) => [new URL(path, location).href, "same-origin"])
    .sort());
});
