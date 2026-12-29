// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import shared from "../../../docs/guide/assets/ph-demo-submit-config.js";
import { catalog, coreModule, datasets, tables } from "./fixtures.mjs";

const { createOracle } = shared;
const started = performance.now();
const edge = createOracle(coreModule, datasets, catalog);
const startupMs = performance.now() - started;
const challenge = {
  queryShuffleSeedHex: "0xa1b2c3d4e5f60718",
  probeIndices: [
    17, 409, 1337, 2048, 4095, 8191, 12289, 16384,
    19999, 23456, 27001, 28901, 29999, 30500, 30999, 31015,
  ],
};

test("the sweep catalog covers the browser's AOT seed overrides", () => {
  const path = new URL("../../../docs/guide/assets/wasm/fixtures/manifest.json", import.meta.url);
  const manifest = JSON.parse(readFileSync(path, "utf8"));
  for (const { datasetId, hashFunctionId, layoutFlags, seeds } of manifest.tables) {
    assert.ok(catalog[datasetId].some(t => t.hashFunctionId === hashFunctionId &&
      t.layoutFlags === layoutFlags && seeds.every((s, i) => s === t.seeds[i])));
  }
});

for (const [id, sweep] of Object.entries(tables)) {
  const client = createOracle(coreModule, { [id]: datasets[id] });
  const n = datasets[id].byteLength / 4;
  const primary = sweep[4];
  const probes = [...challenge.probeIndices.slice(0, 15), n - 1];
  const live = { ...challenge, probeIndices: probes };

  test(`${id}: every layout, pin and live solution verifies against the real key buffer`, () => {
    // The solver assigns canonical keys their original ordinal. The additive
    // checksum covers the query ring, independent of permutation order.
    const expected = {
      queryChecksum: id === "hologram-31016" ? 15855568 : 19013880,
      probeSlots: probes,
    };
    assert.equal(sweep.length, 6);
    for (const flags of [0, 1, 3, 11]) {
      const all = catalog[id].filter(t => t.layoutFlags === flags);
      const family = new Map(all.map(t => [t.hashFunctionId, t]));
      assert.equal(family.size, 6);
      for (const t of all) assert.deepEqual(edge(id, t, live), expected);
      const group = [...family.values()];
      assert.deepEqual(edge(id, group[0], live, group), expected);
      assert.deepEqual(client(id, group[0], live, group), expected);
    }
  });

  test(`${id}: malicious tuples cannot bypass the WASM build or alias cached tables`, () => {
    const invalid = { ...primary, seeds: [0, 0, 0, 0, 0] };
    for (const verify of [client, edge]) {
      for (const change of [
        invalid, { layoutFlags: 5 }, { bank1Elements: 0xffffffff },
        { hashFunctionId: 7 }, { seeds: [1, 2, 3] }, { seeds: [1, -1, 3, 0, 0] },
        { seeds: [1, 4294967296, 3, 0, 0] }, { seeds: [1, 2, 3, 4, 5] },
      ]) {
        assert.throws(() => verify(id, { ...primary, ...change }, live));
      }
      assert.throws(() => verify(id, primary, { ...live, probeIndices: probes.slice(1) }));
      assert.throws(() => verify(id, primary, { ...live, probeIndices: [n, ...probes.slice(1)] }));
      assert.throws(() => verify(id, primary, live, [invalid, ...sweep.slice(1)]));
      assert.throws(() => verify(id, primary, live, [sweep[1], ...sweep.slice(1)]));
      assert.throws(() => verify(id, primary, live, sweep.slice(1)));
      for (let i = 0; i < sweep.length; i++) {
        const tampered = [...sweep];
        tampered[i] = { ...sweep[i], seeds: invalid.seeds };
        assert.throws(() => verify(id, primary, live, tampered));
      }
      assert.deepEqual(verify(id, primary, live, sweep).probeSlots, probes);
    }
  });
}

test("the browser's timed calibration preserves the proof and can be cancelled", async () => {
  const id = "hologram-31016";
  const primary = tables[id][4];
  const expected = edge(id, primary, challenge);
  const start = performance.now();
  const run = signal => shared.phDemoFallback(coreModule, datasets[id], id, primary, challenge, [], signal);
  assert.deepEqual(await run(), expected);
  assert.ok(performance.now() - start >= 250);
  const controller = new AbortController();
  const pending = run(controller.signal);
  controller.abort();
  await assert.rejects(pending, { name: "AbortError" });
});

function summarize(times) {
  times.sort((a, b) => a - b);
  const mean = times.reduce((a, b) => a + b, 0) / times.length;
  const percentile = p => times[Math.ceil(p * times.length) - 1];
  const report = [mean, percentile(.5), percentile(.95)].map(v => v.toFixed(3)).join("/");
  return { report, median: percentile(.5) };
}

test("steady-state WASM verification CPU including all six sweep bijections", t => {
  const clock = process.threadCpuUsage || process.cpuUsage;
  t.diagnostic(`Isolate startup ${startupMs.toFixed(2)} ms. Mean/p50/p95 in ms (${clock.name}).`);
  for (const [id, sweep] of Object.entries(tables)) {
    for (const extras of [[], sweep]) {
      const cpu = [];
      const wall = [];
      for (let i = 0; i < 36; i++) {
        const startCpu = clock();
        const startWall = performance.now();
        edge(id, sweep[i % sweep.length], challenge, extras);
        wall.push(performance.now() - startWall);
        const { user, system } = clock(startCpu);
        cpu.push((user + system) / 1000);
      }
      const summary = summarize(cpu);
      t.diagnostic(`${id} ×${extras.length || 1}: CPU ${summary.report}, wall ${summarize(wall).report}`);
      // Use median CPU to avoid failures caused by scheduling stalls.
      assert.ok(summary.median < (extras.length ? 4 : 3), `CPU budget exceeded: ${summary.report}`);
    }
  }
});
