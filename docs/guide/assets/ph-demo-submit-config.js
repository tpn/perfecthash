// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// Source revision of the bundled WASM. Refresh when updating the SDK or fixtures.
const demoWasmCommit = "f60b4f5d2862e554b1044d946a28110a7249755f";

// Public deployment values. Never put OAuth or Turnstile secrets here.
if (typeof window !== "undefined") {
  let enabled = location.origin === "https://perfecthash.trent.me";
  let workerOrigin = "https://perfecthash-demo-submit.agents-007.workers.dev";
  let turnstileSiteKey = "0x4AAAAAAHIenA_c73LhpR2-";

  // A link to the public demo cannot change where credentials are sent.
  const loopback = ["localhost", "127.0.0.1"];
  if (loopback.includes(location.hostname)) {
    const override = new URLSearchParams(location.search).get("submitApi");
    if (override && /^http:\/\/(?:localhost|127\.0\.0\.1)(?::\d{1,5})?$/.test(override)) {
      enabled = true;
      workerOrigin = override;
      turnstileSiteKey = "1x00000000000000000000AA";
    }
  }
  window.PERFECTHASH_DEMO_SUBMIT_CONFIG = Object.freeze({
    enabled,
    workerOrigin,
    turnstileSiteKey,
    benchmarksRepoUrl: "https://github.com/tpn/perfecthash-benchmarks",
    perfecthashCommit: demoWasmCommit,
  });
  window.phDemoFiles = phDemoFiles;
  window.phDemoFallback = phDemoFallback;
} else if (typeof DedicatedWorkerGlobalScope !== "undefined") {
  // The calibration runs in a disposable same-origin worker so the dialog
  // stays responsive and closing it can stop the work immediately.
  self.onmessage = async ({ data }) => {
    const { module, keys, datasetId, chmTable, challenge, sweepTables } = data;
    try {
      self.postMessage(await phDemoFallback(module, keys, datasetId, chmTable, challenge, sweepTables));
    } catch {
      self.postMessage({ error: "invalid_proof" });
    }
  };
} else if (typeof module !== "undefined") {
  // The Node bundler includes these same pure functions in the Worker.
  module.exports = { createOracle, phDemoFiles, phDemoFallback, demoWasmCommit };
}

// Calibrate in the browser only. If the dedicated worker is unavailable,
// yield between timed passes so the dialog can still cancel the operation.
function phDemoFallback(module, keys, datasetId, chmTable, challenge, sweepTables, signal) {
  const verify = createOracle(module, { [datasetId]: keys });
  return verify(datasetId, chmTable, challenge, sweepTables, async run => {
    for (let pass = 0; pass < 16; pass++) {
      if (signal) {
        await new Promise(resolve => setTimeout(resolve, 0));
        signal.throwIfAborted();
      }
      const start = performance.now();
      let count = 0;
      do {
        if (++count > 4096) throw new Error("Calibration clock stalled");
        run();
      } while (performance.now() - start < 16);
    }
  });
}

function createOracle(module, datasets, catalog = null) {
  const E = new WebAssembly.Instance(module).exports;
  const check = ok => {
    if (!ok) throw new Error("Invalid Chm01 proof");
  };
  const u32 = v => Number.isInteger(v) && v >= 0 && v <= 0xffffffff;
  const out = E.PhWasmAlloc(4, 4);
  const queries = E.PhWasmAlloc(1024 * 4, 16);
  check(out && queries && E.PhWasmGetAbiVersion() === 1);

  function tuple(t) {
    const { hashFunctionId: h, layoutFlags: f, bank1Elements: a, bank2Elements: b, seeds } = t;
    check(Object.keys(t).length === 5 && u32(h) && h >= 1 && h <= 6 &&
      [0, 1, 3, 11].includes(f) && u32(a) && a > 0 && u32(b) && a + b <= 131744 &&
      Array.isArray(seeds) && seeds.length === 5 && seeds.every(u32) &&
      (h === 4 || h === 6 || (seeds[3] === 0 && seeds[4] === 0)));
    return [h, f, a, b, ...seeds];
  }

  function build(keys, n, args) {
    check(E.PhWasmBuildChm01FromSeedsEx(keys, n, 4, ...args, out) === 0);
    return new DataView(E.memory.buffer).getUint32(out, true);
  }

  // The Worker builds the demo's deterministic sweep tables once per isolate.
  // A cache entry is scoped to all nine integers and the canonical key set.
  // Every request still checks the full bijection, including on cache hits.
  const fixtures = new Map();
  for (const [id, bytes] of Object.entries(datasets)) {
    const n = id === "hologram-31016" ? 31016 : id === "mshtml-37209" ? 37209 : 0;
    check(n && bytes.byteLength === n * 4);
    const keys = E.PhWasmAlloc(bytes.byteLength, 16);
    check(keys);
    new Uint8Array(E.memory.buffer, keys, bytes.byteLength).set(new Uint8Array(bytes));
    const tables = new Map();
    const shapes = new Set();
    for (const t of catalog?.[id] || []) {
      const args = tuple(t);
      tables.set(args.join(), build(keys, n, args));
      shapes.add(args.slice(0, 4).join());
    }
    fixtures.set(id, { n, keys, shapes, tables });
  }

  // All work below is synchronous. Reuse just the scratch arena between
  // calls, leaving the immutable tables and key buffers below the mark.
  const mark = E.PhWasmGetHeapMark();
  return function verify(id, chmTable, challenge, sweepTables = [], calibrate = false) {
    const fixture = fixtures.get(id);
    check(fixture && Array.isArray(sweepTables) && [0, 6].includes(sweepTables.length));
    const { n, keys, shapes, tables } = fixture;
    const { queryShuffleSeedHex, probeIndices } = challenge;
    check(/^0x[0-9a-f]{16}$/i.test(queryShuffleSeedHex) &&
      Array.isArray(probeIndices) && probeIndices.length === 16 &&
      probeIndices.every(i => u32(i) && i < n));

    const primary = tuple(chmTable);
    check(!catalog || shapes.has(primary.slice(0, 4).join()));
    const seen = new Set();
    for (const table of sweepTables) {
      const args = tuple(table);
      check(!seen.has(args[0]) && args[1] === primary[1]);
      seen.add(args[0]);
      if (args[0] === primary[0]) {
        check(args.join() === primary.join());
        continue;
      }
      E.PhWasmRewindHeap(mark);
      const ptr = catalog ? tables.get(args.join()) : build(keys, n, args);
      check(ptr && E.PhWasmVerifyTable(ptr, keys, n) === 0);
    }

    E.PhWasmRewindHeap(mark);
    // The winning sweep row can use the same exact-tuple cache as its
    // peers. Always rebuild a single submission from its five seed words.
    const winner = sweepTables.length ? tables.get(primary.join()) : undefined;
    const ptr = winner ?? build(keys, n, primary);
    check(E.PhWasmVerifyTable(ptr, keys, n) === 0);
    check(E.PhWasmPrepareQueries32(keys, n, 1024, BigInt(queryShuffleSeedHex), queries) === 0);
    const queryChecksum = E.PhWasmBenchThroughput32(ptr, queries, 1024, 1) >>> 0;
    const view = new Uint32Array(E.memory.buffer, keys, n);
    const probeSlots = probeIndices.map(i => E.PhWasmLookup32(ptr, view[i]) >>> 0);
    const proof = { queryChecksum, probeSlots };
    if (!calibrate) return proof;
    return calibrate(() => E.PhWasmBenchThroughput32(ptr, queries, 1024, 64)).then(() => proof);
  };
}

// The preview and the Worker use exactly the same serializer. A signed-in
// preview shows the files as they will appear if the edge checks succeed.
function phDemoFiles(data, user, ua) {
  function requireValue(ok, reason = "invalid_report") {
    if (!ok) throw new Error(reason);
  }
  function fields(object, names) {
    const keys = names.split(" ");
    requireValue(object && !Array.isArray(object) && Object.keys(object).length === keys.length &&
      keys.every(k => Object.hasOwn(object, k)));
  }
  function matches(s, re) {
    return typeof s === "string" && re.test(s);
  }

  const { dataset, configuration, device: d, chmTable, results, submittedUtc } = data;
  fields(dataset, "id");
  fields(configuration, "presetId layoutId");
  fields(d, "display category os browserEngine hardwareConcurrency simd128 crossOriginIsolated screenLogical devicePixelRatio webglRendererHint uaPlatformHint uaModelHint");
  const n = dataset.id === "hologram-31016" ? 31016 : dataset.id === "mshtml-37209" ? 37209 : 0;
  requireValue(n && ["standard", "thorough"].includes(configuration.presetId), "unsupported_run");
  requireValue(data.perfecthashCommit === demoWasmCommit &&
    matches(submittedUtc, /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/) &&
    Number.isFinite(Date.parse(submittedUtc)) &&
    new Date(submittedUtc).toISOString().replace(".000Z", "Z") === submittedUtc);
  const os = ["iOS", "iPadOS", "Android", "macOS", "Windows", "Linux", "WebAssembly"];
  const engines = [
    "Safari (WebKit)", "Samsung Internet (V8)", "Edge Android (V8)", "Edge (V8)",
    "Chrome iOS (WebKit)", "Chrome Android (V8)", "Chromium (V8)", "Firefox iOS (WebKit)",
    "Firefox Android (SpiderMonkey)", "Firefox (SpiderMonkey)", "Browser",
  ];
  requireValue(matches(d.display, /^[A-Za-z0-9 ._()+-]{2,48}$/) &&
    !/^[=+.-]|\.\./.test(d.display) && d.display.trim() === d.display, "invalid_device");
  const slug = d.display.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  requireValue(slug.length >= 2 && ["mobile", "tablet", "desktop"].includes(d.category) &&
    os.includes(d.os) && engines.includes(d.browserEngine) &&
    (d.hardwareConcurrency === null || (Number.isInteger(d.hardwareConcurrency) &&
      d.hardwareConcurrency >= 1 && d.hardwareConcurrency <= 1024)) &&
    typeof d.simd128 === "boolean" && typeof d.crossOriginIsolated === "boolean" &&
    matches(d.screenLogical, /^[1-9]\d{0,4}x[1-9]\d{0,4}$/) &&
    Number.isFinite(d.devicePixelRatio) && d.devicePixelRatio > 0 && d.devicePixelRatio <= 32 &&
    [null, "Apple GPU", "AMD", "Intel", "NVIDIA", "Adreno", "Mali"].includes(d.webglRendererHint) &&
    os.includes(d.uaPlatformHint) && d.uaModelHint === null, "invalid_device");

  const flags = [];
  if (/iphone/i.test(d.display) && !/iPhone/i.test(ua)) {
    flags.push("claimed Apple iPhone on non-iOS UA");
  }
  if (/ipad/i.test(d.display) && !/iPad|Macintosh/i.test(ua)) {
    flags.push("claimed iPad on non-iPadOS UA");
  }
  if (/pixel|galaxy/i.test(d.display) && !/Android/i.test(ua)) {
    flags.push("claimed Android device on non-Android UA");
  }
  if (d.category === "mobile" && d.hardwareConcurrency > 16) {
    flags.push("unusual mobile core count");
  }

  const hashes = [null, "MultiplyShiftR", "MultiplyShiftRX", "Mulshrolate2RX",
    "Mulshrolate4RX", "XorShiftMultiplyRX", "MultiplyXorShiftMultiplyRX"];
  const layouts = new Map([
    [0, ["classic", "ClassicPow2"]], [1, ["bipartite", "BipartitePow2"]],
    [3, ["fastrange", "FastRange"]], [11, ["fastrange_skew", "FastRangeSkew"]],
  ]);
  const [layout, graph] = layouts.get(chmTable.layoutFlags) || [];
  requireValue(layout && configuration.layoutId === layout);
  const tables = data.sweepTables ?? [chmTable];
  requireValue(Array.isArray(tables) && tables.length === (data.sweepTables ? 6 : 1));
  const byHash = new Map();
  for (const t of [chmTable, ...tables]) {
    fields(t, "hashFunctionId layoutFlags bank1Elements bank2Elements seeds");
    const uint = x => Number.isInteger(x) && x >= 0 && x <= 0xffffffff;
    requireValue(uint(t.hashFunctionId) && hashes[t.hashFunctionId] &&
      t.layoutFlags === chmTable.layoutFlags && uint(t.bank1Elements) && uint(t.bank2Elements) &&
      Array.isArray(t.seeds) && t.seeds.length === 5 && t.seeds.every(uint));
    const elements = t.bank1Elements + t.bank2Elements;
    const bits = t.layoutFlags >= 3 || (n <= 32767 && elements <= 65536) ? 16 : 32;
    byHash.set(hashes[t.hashFunctionId], { elements, bits });
  }
  const primary = hashes[chmTable.hashFunctionId];
  const { elements, bits } = byHash.get(primary);
  // PhWasmFlatHashCapacity and the single-shard PhWasmPilotComputeDimensions
  // for the two canonical datasets.
  const baselines = new Map([
    ["Baseline_WASM_BinarySearch", ["SortedArray", "LowerBound", n]],
    ["Baseline_WASM_FlatHash", ["LinearProbe50", "Fibonacci", 2 ** Math.ceil(Math.log2(n * 2))]],
    ["Baseline_JS_Map", ["JSMap", "EngineHash", n]],
    ["CompactPilot_WASM", ["CompactPilot", "SplitMix64Pilot", Math.ceil(n * 10 / 36)]],
  ]);
  const header = "cpu,os,fixture,n,graph,bits,hash,elements,contract,tier,width,isa,samples,queries,ns_per_key,q1_ns_per_key,q3_ns_per_key,min_ns_per_key,gkeys_per_s";
  const csv = [header];
  const seen = new Set();
  const measured = new Set();
  let latency = false;
  requireValue(Array.isArray(results) && results.length >= 8 && results.length <= 64, "missing_rows");
  for (const row of results) {
    requireValue(Array.isArray(row) && row.length === 15 && row.every(x => typeof x === "string"));
    const [g, b, hash, size, contract, tier, width, isa, samples, queries] = row;
    const key = [tier, hash, contract].join(":");
    requireValue(!seen.has(key) && ["throughput", "latency"].includes(contract));
    seen.add(key);
    const dependent = contract === "latency";
    latency ||= dependent && !tier.startsWith("Baseline_");
    if (baselines.has(tier)) {
      const [expectedGraph, expectedHash, capacity] = baselines.get(tier);
      requireValue(g === expectedGraph && hash === expectedHash && b === "32" &&
        width === "1" && isa === (tier === "Baseline_JS_Map" ? "JS" : "wasm32") &&
        size === String(capacity));
    } else {
      const t = byHash.get(hash);
      const simd = tier === "RawDog_WASM_SIMD128";
      const aot = tier === "AOT_WASM_SIMD128";
      requireValue(t && g === graph && b === String(t.bits) && size === String(t.elements) &&
        (simd || aot || tier === "Generic_WASM_Chm01" || tier === "RawDog_WASM_Scalar") &&
        (!simd || !dependent) && (!(simd || aot) || d.simd128) &&
        width === (simd || aot ? "4" : "1") && isa === (simd || aot ? "wasm-simd128" : "wasm32"));
      if (!dependent) measured.add(hash);
    }
    requireValue(samples === (configuration.presetId === "standard" ? "7" : "9") &&
      /^[1-9]\d{0,9}$/.test(queries) && +queries >= 256 && +queries <= 0xffffffff);
    const metrics = row.slice(10);
    requireValue(metrics.every(x => /^\d{1,8}(?:\.\d{1,9})?$/.test(x) && +x > 0), "invalid_timing");
    const [ns, q1, q3, min, rate] = metrics.map(Number);
    // A dependent L1d load cannot run at the SIMD throughput rate.
    const floor = dependent ? (tier === "Baseline_WASM_BinarySearch" ? 2.50 : 0.55) : 0.20;
    requireValue(ns >= floor && ns <= 50000 && min <= q1 && q1 <= ns &&
      ns <= q3 * 1.001 && Math.abs(rate - 1 / ns) <= 0.015, "invalid_timing");
    // Preserve SDK rounding (both columns have six fractional digits).
    // Within the protocol tolerance, normalize any larger discrepancy so
    // slow rows cannot publish an inflated rate alongside a valid median.
    const rounding = 0.00000051 * (1 + 1 / (ns * ns));
    const published = Math.abs(rate - 1 / ns) <= rounding ? row :
      [...row.slice(0, -1), (1 / ns).toFixed(6)];
    csv.push([d.display, d.os, dataset.id, n, ...published].join(","));
  }
  requireValue(latency && measured.has(primary) && measured.size === tables.length, "missing_rows");
  const common = {
    schema_version: "1.0.0", platform_slug: slug, device_display: d.display,
    os: d.os, browser_engine: d.browserEngine,
  };
  const json = value => JSON.stringify(value, null, 2) + "\n";
  const files = {
    "submission.json": json({
      ...common, track: "wasm", device_category: d.category, github_user: user?.login ?? null,
      github_user_id: user?.id ?? null, submitted_utc: submittedUtc,
      perfecthash_commit: data.perfecthashCommit, dataset_id: dataset.id, number_of_keys: n,
      key_bits: 32, preset_id: configuration.presetId, layout_id: layout,
      primary_hash: primary, simd128: d.simd128, oracle_verified: true,
      edge_challenge_verified: Boolean(user),
      chm_table: {
        hash_name: primary, number_of_table_elements: elements,
        bank1_elements: chmTable.bank1Elements, bank2_elements: chmTable.bank2Elements,
        bits_per_key: Math.round(elements * bits * 100 / n) / 100, seeds: chmTable.seeds,
      },
    }),
    "wasm_environment.json": json({
      ...common, hardware_concurrency: d.hardwareConcurrency, wasm_simd128: d.simd128,
      cross_origin_isolated: d.crossOriginIsolated, screen_logical: d.screenLogical,
      device_pixel_ratio: d.devicePixelRatio, webgl_renderer_hint: d.webglRendererHint,
      ua_platform_hint: d.uaPlatformHint, ua_model_hint: d.uaModelHint, plausibility_flags: flags,
    }),
    "results.csv": csv.join("\n") + "\n",
  };
  const pii = /\b(?:[a-f0-9]{2}-){5}[a-f0-9]{2}\b|[@/\\]|\.\.|\b(?:private cpu|preprod|colossus)\b|(?:\d{1,3}\.){3}\d{1,3}/i;
  const credential = /(?:gh[pousr]_[a-z0-9]{12,}|github_pat_|bearer +|eyJ[\w-]{10,}\.)/i;
  for (const file of Object.values(files)) {
    requireValue(!pii.test(file) && !credential.test(file), "private_data");
  }
  return files;
}
