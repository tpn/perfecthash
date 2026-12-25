// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Dedicated Web Worker for PerfectHash Mobile & WebAssembly Benchmarking.
// Keeps iOS / iPadOS Safari UI responsive at 60-120Hz while isolating solver
// and lookup timing from main-thread layout and paint interrupts.

import { PerfectHashWasmEngine } from "./perfecthash-wasm.mjs";

let enginePromise = null;
let activeEngine = null;

async function ensureEngine(initPayload) {
  if (!enginePromise) {
    enginePromise = (async () => {
      let aotManifest = null;
      if (initPayload.aotManifestUrl) {
        try {
          const resp = await fetch(initPayload.aotManifestUrl);
          if (resp.ok) {
            aotManifest = await resp.json();
          }
        } catch {
          aotManifest = null;
        }
      }
      let aotWasmSource = null;
      if (initPayload.aotWasmUrl && aotManifest) {
        aotWasmSource = initPayload.aotWasmUrl;
      }
      activeEngine = await PerfectHashWasmEngine.create({
        coreWasmSource: initPayload.coreWasmUrl,
        aotWasmSource,
        aotManifest,
      });
      return activeEngine;
    })().catch((err) => {
      enginePromise = null;
      throw err;
    });
  }
  return enginePromise;
}

self.addEventListener("message", async (event) => {
  const msg = event.data || {};
  const { id, type, payload } = msg;

  if (type === "abort") {
    if (activeEngine) {
      activeEngine.abort();
    }
    return;
  }

  try {
    if (type === "init") {
      const engine = await ensureEngine(payload);
      self.postMessage({
        id,
        type: "ready",
        payload: {
          abiVersion: engine.E.PhWasmGetAbiVersion(),
          simd128Supported: engine.simdSupported,
          hasAotFixtures: Boolean(engine.aotInstance),
          aotTableCount: engine.aotManifest ? engine.aotManifest.tables.length : 0,
        },
      });
      return;
    }

    if (type === "runSuite") {
      const engine = await ensureEngine(payload.init);
      let runConfig = { ...payload.config };

      // Fetch bundled .keys file inside the worker if requested by URL
      if (runConfig.bundledFileUrl && !runConfig.rawKeyBytes) {
        self.postMessage({
          id,
          type: "progress",
          payload: {
            phase: "fetch_keys",
            percent: 2,
            detail: `Fetching ${runConfig.datasetLabel || "canonical key set"}...`,
          },
        });
        const resp = await fetch(runConfig.bundledFileUrl);
        if (!resp.ok) {
          throw new Error(
            `Failed to fetch dataset ${runConfig.bundledFileUrl}: HTTP ${resp.status}`
          );
        }
        runConfig.rawKeyBytes = new Uint8Array(await resp.arrayBuffer());
      }

      const report = await engine.runBenchmarkSuite(runConfig, (progress) => {
        self.postMessage({
          id,
          type: "progress",
          payload: progress,
        });
      });

      self.postMessage({
        id,
        type: "result",
        payload: report,
      });
      return;
    }
  } catch (err) {
    self.postMessage({
      id,
      type: "error",
      payload: {
        message: err && err.message ? err.message : String(err),
      },
    });
  }
});
