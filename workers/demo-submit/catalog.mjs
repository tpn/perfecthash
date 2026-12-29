// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import {
  BUNDLED_DATASETS, HASH_CATALOG, LAYOUT_CATALOG,
  evaluateSolveBudgetPolicy, readTableDescriptor,
} from "../../wasm/js/perfecthash-wasm.mjs";

// Build-time only. The demo either uses pinned seeds or accepts the first
// solution from a fixed RNG stream. A smaller budget can fall back to pins,
// but cannot select a later solution. Store just the tuples in the bundle.
export function demoCatalog(module, datasets) {
  const E = new WebAssembly.Instance(module).exports;
  const catalog = {};
  for (const [id, data] of Object.entries(datasets)) {
    const ds = BUNDLED_DATASETS.find(d => d.id === id);
    const n = ds.expectedCount;
    if (data.byteLength !== n * 4) throw new Error("Incorrect fixture size");
    E.PhWasmResetHeap();
    const keys = E.PhWasmAlloc(data.byteLength, 16);
    new Uint8Array(E.memory.buffer, keys, data.byteLength).set(new Uint8Array(data));
    const out = E.PhWasmAlloc(4, 4);
    const mark = E.PhWasmGetHeapMark();
    catalog[id] = [];
    for (const { id: layoutId, flags: layoutFlags } of Object.values(LAYOUT_CATALOG)) {
      for (const { id: hashFunctionId } of HASH_CATALOG) {
        const policy = evaluateSolveBudgetPolicy({
          datasetId: id, layoutId, hashFunctionId, maxSolveAttempts: 4096,
        });
        const args = [keys, n, 4, hashFunctionId, layoutFlags];
        function collect(status) {
          if (status !== 0) throw new Error(`Failed to solve ${id}/${layoutId}/${hashFunctionId}`);
          const ptr = new DataView(E.memory.buffer).getUint32(out, true);
          const t = readTableDescriptor(E.memory.buffer, ptr);
          catalog[id].push({
            hashFunctionId, layoutFlags,
            bank1Elements: t.bank1Elements, bank2Elements: t.bank2Elements,
            seeds: [t.seed1, t.seed2, t.seed3, t.seed4, t.seed5],
          });
          E.PhWasmRewindHeap(mark);
        }
        if (policy.hasPinnedSeeds) {
          collect(E.PhWasmBuildChm01FromSeedsEx(
            ...args, ...(policy.resizedBanks || [0, 0]), ...policy.pinnedSeeds, out,
          ));
        }
        if (!policy.useFixedSeed) {
          collect(E.PhWasmSolveChm01(...args, 4096, 12345n, out));
        }
      }
    }
  }
  return catalog;
}
