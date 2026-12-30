// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import test from "node:test";
import { PerfectHashWasmEngine } from "../js/perfecthash-wasm.mjs";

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
