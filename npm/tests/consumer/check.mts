// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import {
  buildTable, compileRawDogWasmJit, createEngine, loadBundle,
  PerfectHashWasmEngine, PerfectHashWasmTable, readTableDescriptor,
} from "perfecthash";

const table: PerfectHashWasmTable<number> = await buildTable([0, 4, 7, 13, 21]);
const simd: boolean = table.compileJit().simdCompiled;
const slots: Uint32Array = table.indexMany(new Uint32Array([7, 13]), new Uint32Array(2));
const slot: number | null = table.lookupExact(42);
const restored = await loadBundle(table.toBundle(), { exact: true });
const member: boolean = restored.has(7);
const wide = await buildTable(new BigUint64Array([1n, 3n]), { algorithm: "compactPilot" });
const index: number = wide.index(3n);
// @ts-expect-error a 64-bit table takes bigint keys
wide.index(3);
// @ts-expect-error a 32-bit table takes number keys
table.indexMany([1n, 2n]);

const engine: PerfectHashWasmEngine = await createEngine();
function compile(ptr: number) {
  const descriptor = readTableDescriptor(engine.memory.buffer, ptr);
  return compileRawDogWasmJit(descriptor, engine.memory).exports;
}

async function latency() {
  const { results } = await engine.runBenchmarkSuite({ mode: "latency" });
  return results.map(row => row.latency?.medianNsPerLookup);
}
