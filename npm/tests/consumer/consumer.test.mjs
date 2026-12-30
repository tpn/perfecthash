// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import test from "node:test";
import { pathToFileURL } from "node:url";
import {
  buildTable, compileRawDogWasmJit, createEngine, loadBundle,
  PerfectHashWasmEngine, PerfectHashWasmTable,
} from "perfecthash";

const keys = Uint32Array.from({ length: 1027 }, (_, i) => Math.imul(i, 0x9e3779b1));

test("automatic Node loader, exact membership and in-place SIMD128 batches", async () => {
  const table = await buildTable(keys);
  assert.ok(table instanceof PerfectHashWasmTable);
  assert.equal(table.size, keys.length);
  assert.equal(table.keyBits, 32);
  assert.equal(table.exact, true);
  const slots = table.indexMany(keys);
  assert.deepEqual(slots, Uint32Array.from(keys.keys())); // CHM preserves input order.
  const bundle = table.toBundle();
  assert.equal(table.compileJit().simdCompiled, true);
  const out = new Uint32Array(keys.length + 1).fill(42);
  assert.equal(table.indexMany(keys, out), out);
  assert.equal(out.at(-1), 42);
  assert.deepEqual(out.subarray(0, -1), slots);
  assert.throws(() => table.indexMany(keys, out.subarray(2)), RangeError);

  // Several full chunks and a partial final chunk.
  const queries = new Uint32Array(600003).fill(keys[5]);
  table.indexMany(queries, queries);
  assert.ok(queries.every(slot => slot === slots[5]));
  for (const [i, key] of keys.entries()) {
    assert.equal(table.index(key), slots[i]);
    assert.equal(table.lookupExact(key), slots[i]);
  }
  assert.equal(table.lookupExact(42), null);
  assert.equal(table.has(42), false);
  assert.deepEqual(table.toBundle(), bundle);
  assert.equal(table.compileJit({ enableSimd: false }).simdCompiled, false);
  assert.deepEqual(table.indexMany(keys), slots);
  table.dispose();
  table.dispose();
  assert.throws(() => table.index(0), /disposed/);
  assert.throws(() => table.toBundle(), /disposed/);

  const loaded = await loadBundle(bundle.buffer);
  assert.deepEqual(loaded.indexMany(keys), slots);
  assert.equal(loaded.has(keys[5]), true);
  loaded.dispose();
});

test("memory growth during solve and overlapping output across SIMD128 chunks", async () => {
  // 32-bit assignments and solver scratch exceed the initial 2 MiB.
  const values = Uint32Array.from({ length: 65541 }, (_, i) => Math.imul(i, 0x9e3779b1));
  const table = await buildTable(values);
  const expected = table.indexMany(values);
  assert.equal(table.compileJit().simdCompiled, true);
  const storage = new Uint32Array(values.length + 1);
  storage.set(values);
  const result = table.indexMany(storage.subarray(0, -1), storage.subarray(1));
  assert.deepEqual(result, expected);
  assert.equal(table.lookupExact(values.at(-1)), expected.at(-1));
  const loaded = await loadBundle(table.toBundle());
  assert.deepEqual(loaded.indexMany(values), expected);
  loaded.dispose();
  table.dispose();
});

test("index-only tables and keyless bundles cannot claim membership", async () => {
  const table = await buildTable([0, 7, 11, 19], { exact: false });
  const bytes = table.toBundle();
  const loaded = await loadBundle(bytes);
  assert.equal(loaded.index(11), table.index(11));
  for (const t of [table, loaded]) {
    assert.equal(t.exact, false);
    assert.throws(() => t.has(11), /disabled/);
    assert.throws(() => t.lookupExact(11), /disabled/);
    t.dispose();
  }
  await assert.rejects(loadBundle(bytes, { exact: true }), /embedded keys/);
  new DataView(bytes.buffer, bytes.byteOffset).setUint32(32, 0x40000001, true);
  await assert.rejects(loadBundle(bytes), /Invalid WASM key count/);
});

test("64-bit CHM verifies discarded bits and CompactPilot verifies permuted rows", async () => {
  const high = 1n << 63n;
  const wide = BigUint64Array.from(keys, k => high | BigInt(k));
  for (const algorithm of ["chm01", "compactPilot"]) {
    const table = await buildTable(wide, { algorithm });
    const slots = table.indexMany(wide);
    assert.equal(new Set(slots).size, wide.length);
    assert.equal(table.keyBits, 64);
    if (algorithm === "chm01") {
      assert.equal(table.compileJit().simdCompiled, false);
    } else {
      assert.throws(() => table.compileJit(), /Chm01/);
    }
    const bundle = table.toBundle();
    const loaded = await loadBundle(bundle);
    for (const t of [table, loaded]) {
      for (const [i, key] of wide.entries()) {
        assert.equal(t.lookupExact(key), slots[i]);
        assert.equal(t.lookupExact(key ^ high), null);
      }
      assert.throws(() => t.index(1), RangeError);
      t.dispose();
    }
    const stripped = await loadBundle(bundle, { exact: false });
    assert.equal(stripped.toBundle().length, bundle.length - wide.byteLength);
    stripped.dispose();
  }
});

test("public low-level exports, byte and URL overrides and invalid inputs", async () => {
  const require = createRequire(import.meta.url);
  const wasmUrl = pathToFileURL(require.resolve("perfecthash/perfecthash-core.wasm"));
  const wasmBytes = await readFile(wasmUrl);
  const url = "data:application/wasm;base64," + wasmBytes.toString("base64");
  const engine = await createEngine({ wasmUrl });
  assert.ok(engine instanceof PerfectHashWasmEngine);
  assert.equal(typeof compileRawDogWasmJit, "function");
  const table = await buildTable([1, 2, 3, 4], { wasmBytes });
  const loaded = await loadBundle(table.toBundle(), { wasmUrl: url });
  assert.equal(loaded.index(4), table.index(4));
  assert.throws(() => loaded.index(-1), RangeError);
  table.dispose();
  loaded.dispose();
  await assert.rejects(buildTable([1, 2, 1]), /duplicate/i);
  await assert.rejects(buildTable([1, 2 ** 32]), RangeError);
  await assert.rejects(loadBundle(new Uint8Array(4)), /bundle/i);
});

test("scalar batches support overlapping shared views with distinct buffer handles", async () => {
  const table = await buildTable([1, 3, 5, 7]);
  const memory = new SharedArrayBuffer(20);
  const input = new Uint32Array(memory, 0, 4);
  input.set([7, 5, 3, 1]);
  const out = new Uint32Array(structuredClone(memory), 4, 4);
  assert.deepEqual(table.indexMany(input, out), new Uint32Array([3, 2, 1, 0]));
  table.dispose();
});

test("each CHM layout verifies hits and rejects nonmembers after a bundle round trip", async () => {
  await assert.rejects(buildTable(keys, { layout: "classic" }), /literal key 0/);
  for (const layout of ["classic", "bipartite", "fastrange", "fastrange_skew"]) {
    const members = keys.subarray(1);
    const table = await buildTable(members, { layout });
    const restored = await loadBundle(table.toBundle());
    restored.compileJit();
    for (const key of members) assert.equal(restored.lookupExact(key), table.index(key));
    assert.equal(restored.lookupExact(0), null);
    table.dispose();
    restored.dispose();
  }
});
