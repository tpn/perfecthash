// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Interactive Mobile & WebAssembly Benchmark UI controller for
// https://perfecthash.trent.me/benchmark/

(function () {
  "use strict";

  const currentScriptUrl = (function () {
    if (document.currentScript && document.currentScript.src) {
      return document.currentScript.src;
    }
    const scripts = document.querySelectorAll('script[src*="ph-benchmark.js"]');
    if (scripts.length > 0) {
      return scripts[scripts.length - 1].src;
    }
    return new URL("assets/ph-benchmark.js", window.location.href).href;
  })();

  const wasmBaseUrl = new URL("./wasm/", currentScriptUrl).href;

  function detectDeviceEnvironment() {
    const ua = navigator.userAgent || "";
    const touchPoints = navigator.maxTouchPoints || 0;
    const isIPad =
      /iPad/i.test(ua) ||
      (/Macintosh/i.test(ua) && touchPoints > 1);
    const isIPhone = /iPhone/i.test(ua);
    const isAndroid = /Android/i.test(ua);
    const uaDataMobile =
      navigator.userAgentData && typeof navigator.userAgentData.mobile === "boolean"
        ? navigator.userAgentData.mobile
        : null;
    const isAndroidTablet =
      isAndroid && (uaDataMobile === false || !/Mobile/i.test(ua));
    const isMac = !isIPad && /Macintosh|Mac OS X/i.test(ua);
    const isWindows = /Windows/i.test(ua);
    const isLinux = !isAndroid && /Linux/i.test(ua);

    let os = "WebAssembly";
    let suggestedName = "Browser WASM";
    if (isIPhone) {
      os = "iOS";
      suggestedName = "iPhone (Safari WebKit)";
    } else if (isIPad) {
      os = "iPadOS";
      suggestedName = "iPad (Safari WebKit)";
    } else if (isAndroidTablet) {
      os = "Android";
      suggestedName = "Android Tablet";
    } else if (isAndroid) {
      os = "Android";
      suggestedName = "Android Phone";
    } else if (isMac) {
      os = "macOS";
      suggestedName = "Apple Mac";
    } else if (isWindows) {
      os = "Windows";
      suggestedName = "Windows PC";
    } else if (isLinux) {
      os = "Linux";
      suggestedName = "Linux Host";
    }

    let browserEngine = "Browser";
    if (/SamsungBrowser\//i.test(ua)) {
      browserEngine = "Samsung Internet (V8)";
    } else if (/EdgA\//i.test(ua)) {
      browserEngine = "Edge Android (V8)";
    } else if (/Edg\//i.test(ua)) {
      browserEngine = "Edge (V8)";
    } else if (/Chrome\//i.test(ua) || /CriOS\//i.test(ua)) {
      browserEngine = /CriOS\//i.test(ua)
        ? "Chrome iOS (WebKit)"
        : isAndroid
          ? "Chrome Android (V8)"
          : "Chromium (V8)";
    } else if (/Firefox\//i.test(ua) || /FxiOS\//i.test(ua)) {
      browserEngine = /FxiOS\//i.test(ua)
        ? "Firefox iOS (WebKit)"
        : isAndroid
          ? "Firefox Android (SpiderMonkey)"
          : "Firefox (SpiderMonkey)";
    } else if (/Safari\//i.test(ua)) {
      browserEngine = "Safari (WebKit)";
    }

    const isMobile =
      isIPhone ||
      (isAndroid && !isAndroidTablet) ||
      (window.innerWidth <= 680 && touchPoints > 0);
    return {
      os,
      suggestedName,
      browserEngine,
      isMobile,
      isIPad,
      isIPhone,
      isAndroid,
      isAndroidTablet,
      cores: navigator.hardwareConcurrency || null,
      crossOriginIsolated: Boolean(window.crossOriginIsolated),
      canShare: typeof navigator.share === "function",
    };
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
  }

  function downloadBlob(filename, mimeType, content) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2500);
  }

  //
  // Zero-dependency single-pass syntax highlighter for C11, WebAssembly Text
  // (WAT), and JavaScript (ES2022).  Every token slice is escaped exactly once
  // and split cleanly across line boundaries so HTML tags never cross lines.
  //

  const C_KEYWORDS = new Set([
    "if", "else", "for", "while", "do", "switch", "case", "default",
    "break", "continue", "return", "static", "inline", "const", "extern",
    "typedef", "struct", "union", "enum", "sizeof", "__attribute__",
  ]);

  const C_TYPES = new Set([
    "void", "int", "unsigned", "long", "char", "size_t", "uintptr_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "__uint128_t", "v128_t",
    "ULONG", "ULONGLONG", "USHORT", "BYTE", "BOOLEAN", "HRESULT",
    "PH_WASM_TABLE_DESCRIPTOR", "PH_WASM_INLINE", "PH_WASM_NOINLINE",
    "PH_AOT_INLINE", "PH_AOT_NOINLINE", "PH_AOT_EXPORT",
    "PH_WASM_LIKELY", "PH_WASM_UNLIKELY",
    "_In_", "_Out_", "_Inout_", "_In_opt_", "_In_reads_", "_Out_writes_",
  ]);

  const WAT_FORMS = new Set([
    "module", "import", "func", "export", "param", "result", "local",
    "memory", "global", "type", "mut", "table", "elem", "data",
  ]);

  const WAT_CONTROL = new Set([
    "block", "loop", "if", "then", "else", "end", "br", "br_if",
    "br_table", "return", "select", "call", "call_indirect", "drop",
  ]);

  const WAT_TYPES = new Set(["i32", "i64", "f32", "f64", "v128"]);

  const JS_KEYWORDS = new Set([
    "function", "const", "let", "var", "for", "while", "if", "else",
    "return", "new", "of", "in", "export", "import", "from", "async",
    "await", "true", "false", "null", "undefined", "typeof",
  ]);

  const JS_BUILTINS = new Set([
    "Map", "Set", "Uint32Array", "Uint16Array", "Uint8Array",
    "BigUint64Array", "BigInt", "WebAssembly", "Number", "Math",
    "Array", "Object", "performance",
  ]);

  function tokenizeCode(code, lang) {
    const tokens = [];
    let re;
    if (lang === "wat") {
      re =
        /;;[^\n]*|"(?:\\.|[^"\\])*"|\$[A-Za-z0-9_]+|\b(?:offset|align)=(?:0x[0-9a-fA-F]+|\d+)\b|-?\b0x[0-9a-fA-F]+\b|-?\b\d+\b|\b[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+\b|\b[a-z_][a-z0-9_]*\b|[()]+|[^\s()]+|\s+/g;
    } else if (lang === "js") {
      re =
        /\/\*[\s\S]*?\*\/|\/\/[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b0x[0-9a-fA-F]+n?\b|\b\d+(?:\.\d+)?n?\b|\b[A-Za-z_$]\w*\b|[+\-*/%&|^~!<>=?:;,.()[\]{}]+|\s+/g;
    } else {
      re =
        /\/\*[\s\S]*?\*\/|\/\/[^\n]*|#[a-zA-Z_]\w*|"(?:\\.|[^"\\])*"|<[A-Za-z0-9_./+-]+\.h>|\b0x[0-9a-fA-F]+(?:u|U|ull|ULL|ul|UL)?\b|\b\d+(?:u|U|ull|ULL|ul|UL)?\b|\b[A-Za-z_]\w*\b|[+\-*/%&|^~!<>=?:;,.()[\]{}]+|\s+/g;
    }

    let match;
    while ((match = re.exec(code)) !== null) {
      const text = match[0];
      const nextIdx = re.lastIndex;
      let cls = "";

      if (/^\s+$/.test(text)) {
        cls = "";
      } else if (lang === "wat") {
        if (text.startsWith(";;")) {
          cls = "ph-tok-cmt";
        } else if (text.startsWith('"')) {
          cls = "ph-tok-str";
        } else if (text.startsWith("$")) {
          cls = "ph-tok-var";
        } else if (text.startsWith("offset=") || text.startsWith("align=")) {
          cls = "ph-tok-attr";
        } else if (/^-?(?:0x[0-9a-fA-F]+|\d+)$/.test(text)) {
          cls = "ph-tok-num";
        } else if (WAT_FORMS.has(text)) {
          cls = "ph-tok-kw";
        } else if (WAT_CONTROL.has(text)) {
          cls = "ph-tok-pp";
        } else if (WAT_TYPES.has(text)) {
          cls = "ph-tok-ty";
        } else if (/^(?:v128|i8x16|i16x8|i32x4|i64x2)\./.test(text)) {
          cls = "ph-tok-simd";
        } else if (/^(?:i32|i64|f32|f64|local|global|memory)\./.test(text)) {
          cls = "ph-tok-fn";
        } else if (text === "(" || text === ")") {
          cls = "ph-tok-op";
        }
      } else if (lang === "js") {
        if (text.startsWith("//") || text.startsWith("/*")) {
          cls = "ph-tok-cmt";
        } else if (text.startsWith('"') || text.startsWith("'")) {
          cls = "ph-tok-str";
        } else if (/^(?:0x[0-9a-fA-F]+n?|\d+(?:\.\d+)?n?)$/.test(text)) {
          cls = "ph-tok-num";
        } else if (JS_KEYWORDS.has(text)) {
          cls = "ph-tok-kw";
        } else if (JS_BUILTINS.has(text)) {
          cls = "ph-tok-ty";
        } else if (/^[A-Za-z_$]\w*$/.test(text)) {
          const lookahead = code.slice(nextIdx, nextIdx + 8);
          if (/^\s*\(/.test(lookahead)) {
            cls = "ph-tok-fn";
          }
        } else {
          cls = "ph-tok-op";
        }
      } else {
        if (text.startsWith("//") || text.startsWith("/*")) {
          cls = "ph-tok-cmt";
        } else if (text.startsWith("#")) {
          cls = "ph-tok-pp";
        } else if (text.startsWith('"') || (text.startsWith("<") && text.endsWith(".h>"))) {
          cls = "ph-tok-str";
        } else if (/^(?:0x[0-9a-fA-F]+|\d+)/.test(text)) {
          cls = "ph-tok-num";
        } else if (C_KEYWORDS.has(text)) {
          cls = "ph-tok-kw";
        } else if (C_TYPES.has(text)) {
          cls = "ph-tok-ty";
        } else if (/^wasm_(?:v128|i8x16|i16x8|i32x4|u32x4|i64x2|u64x2)_/.test(text)) {
          cls = "ph-tok-simd";
        } else if (
          /^[A-Z][A-Z0-9_]{2,}$/.test(text) ||
          text.startsWith("PhWasmHash") ||
          text.startsWith("PhWasmAlgorithm")
        ) {
          cls = "ph-tok-cn";
        } else if (/^[A-Za-z_]\w*$/.test(text)) {
          const lookahead = code.slice(nextIdx, nextIdx + 8);
          if (/^\s*\(/.test(lookahead)) {
            cls = "ph-tok-fn";
          }
        } else {
          cls = "ph-tok-op";
        }
      }
      tokens.push({ cls, text });
    }
    return tokens;
  }

  function highlightCodeToHtml(code, lang) {
    const tokens = tokenizeCode(code, lang);
    const lines = [""];
    for (const tok of tokens) {
      const parts = tok.text.split("\n");
      for (let i = 0; i < parts.length; i++) {
        if (i > 0) lines.push("");
        const chunk = parts[i];
        if (!chunk) continue;
        const esc = escapeHtml(chunk);
        lines[lines.length - 1] += tok.cls
          ? `<span class="${tok.cls}">${esc}</span>`
          : esc;
      }
    }
    return lines
      .map((lineHtml) => `<span class="ph-code-line">${lineHtml}</span>`)
      .join("");
  }

  function roundUpPow2U32(value) {
    let v = value >>> 0;
    if (v <= 1) return 1;
    v -= 1;
    v |= v >>> 1;
    v |= v >>> 2;
    v |= v >>> 4;
    v |= v >>> 8;
    v |= v >>> 16;
    return (v + 1) >>> 0;
  }

  function ctz32(value) {
    const v = value >>> 0;
    if (v === 0) return 32;
    return 31 - Math.clz32(v & -v);
  }

  function alignUpU32(value, align) {
    const mask = (align - 1) >>> 0;
    return ((value + mask) & ~mask) >>> 0;
  }

  const RAWDOG_VIEW_SPECS = [
    { id: "c_equiv", label: "C / SIMD Intrinsics" },
    { id: "wat_flat", label: "WASM Stack Ops (Linear)" },
    { id: "js_hex", label: "JS Emitter + .wasm Hex" },
    { id: "wat_sexpr", label: "WAT (Lisp S-Expr)" },
  ];

  const CODE_TIER_SPECS = [
    {
      id: "rawdog_wasm_simd128",
      tabLabel: "RawDog SIMD128",
      lang: "wat",
      langBadge: "WAT · wasm-simd128 (v128)",
      isChm: true,
    },
    {
      id: "rawdog_wasm_scalar",
      tabLabel: "RawDog Scalar",
      lang: "wat",
      langBadge: "WAT · Scalar Immediate",
      isChm: true,
    },
    {
      id: "aot_c_wasm_simd128",
      tabLabel: "AOT C → WASM",
      lang: "c",
      langBadge: "C11 · clang -O3 -msimd128",
      isChm: true,
    },
    {
      id: "generic_wasm_chm01",
      tabLabel: "Generic Chm01",
      lang: "c",
      langBadge: "C11 · Table-Driven Descriptor",
      isChm: true,
    },
    {
      id: "compact_pilot_wasm",
      tabLabel: "CompactPilot (~2.6 bpk)",
      lang: "c",
      langBadge: "C11 · PilotMphf Bucket-Pilot",
      isChm: false,
    },
    {
      id: "baseline_wasm_flathash",
      tabLabel: "WASM FlatHash",
      lang: "c",
      langBadge: "C11 · 50%-Load Linear Probing",
      isChm: false,
    },
    {
      id: "baseline_wasm_bsearch",
      tabLabel: "WASM BinarySearch",
      lang: "c",
      langBadge: "C11 · Branchless Lower-Bound",
      isChm: false,
    },
    {
      id: "baseline_js_map",
      tabLabel: "JS Map.get()",
      lang: "js",
      langBadge: "JavaScript · Engine Built-in",
      isChm: false,
    },
  ];

  async function mountBenchmarkApp(host) {
    const envInfo = detectDeviceEnvironment();
    const sdkUrl = new URL("perfecthash-wasm.mjs", wasmBaseUrl).href;
    const sdk = await import(sdkUrl);

    const {
      BUNDLED_DATASETS,
      HASH_CATALOG,
      LAYOUT_CATALOG,
      BENCHMARK_PRESETS,
      PerfectHashWasmEngine,
      compileRawDogWasmJit,
      defaultMaxSolveAttemptsForHash,
      layoutFromFlags,
      parseKeysOrBundle,
      formatLeaderboardCsv,
      formatMarkdownSummary,
      supportsWasmSimd128,
    } = sdk;

    function recommendedSolveAttempts(suiteMode, hashFunctionId) {
      if (suiteMode === "hash_sweep") {
        return 4096;
      }
      return defaultMaxSolveAttemptsForHash(hashFunctionId);
    }

    const params = new URLSearchParams(window.location.search);
    const initialDataset =
      BUNDLED_DATASETS.find((d) => d.id === params.get("dataset"))?.id ||
      "hologram-31016";
    const initialDsMeta = BUNDLED_DATASETS.find((d) => d.id === initialDataset);
    const initialHashObj =
      HASH_CATALOG.find(
        (h) =>
          h.name.toLowerCase() === (params.get("hash") || "").toLowerCase() ||
          String(h.id) === params.get("hash")
      ) ||
      HASH_CATALOG.find((h) => h.id === (initialDsMeta?.defaultHashId || 5)) ||
      HASH_CATALOG.find((h) => h.id === 5);
    const initialLayout =
      LAYOUT_CATALOG[params.get("layout")]?.id ||
      initialDsMeta?.defaultLayout ||
      "fastrange";
    const initialPreset =
      BENCHMARK_PRESETS[params.get("preset")]?.id ||
      (envInfo.isMobile ? "quick" : "standard");
    const initialSuite =
      params.get("suite") === "hash_sweep" ? "hash_sweep" : "tier_matrix";
    const parsedAttempts = Number(params.get("attempts"));
    const hasExplicitUrlAttempts =
      params.has("attempts") &&
      [128, 256, 512, 2048, 4096].includes(parsedAttempts);
    const initialMaxAttempts = hasExplicitUrlAttempts
      ? parsedAttempts
      : recommendedSolveAttempts(initialSuite, initialHashObj.id);

    const state = {
      suiteMode: initialSuite, // "tier_matrix" | "hash_sweep"
      datasetId: initialDataset,
      hashFunctionId: initialHashObj.id,
      layoutId: initialLayout,
      presetId: initialPreset,
      maxSolveAttempts: initialMaxAttempts,
      solveCapEditedByUser: hasExplicitUrlAttempts,
      contractMode: "both", // "both" | "throughput" | "latency"
      deviceName: params.get("device") || envInfo.suggestedName,
      deviceEditedByUser: Boolean(params.get("device")),
      customUpload: null, // parsed output of parseKeysOrBundle
      running: false,
      progress: null,
      error: null,
      report: null,
      hashSweepReports: null,
      sweepChmTables: {},
      codeTierId: supportsWasmSimd128()
        ? "rawdog_wasm_simd128"
        : "rawdog_wasm_scalar",
      codeHashId: initialHashObj.id,
      codeLayoutId: initialLayout,
      rawdogView: "c_equiv", // "c_equiv" | "wat_flat" | "js_hex" | "wat_sexpr"
      chartMetric: "throughput", // "throughput" | "latency" | "footprint"
      toast: "",
      workerReady: false,
      simdSupported: supportsWasmSimd128(),
      hasAotFixtures: false,
    };

    const initUrls = {
      coreWasmUrl: new URL("perfecthash-core.wasm", wasmBaseUrl).href,
      aotWasmUrl: new URL("perfecthash-aot-fixtures.wasm", wasmBaseUrl).href,
      aotManifestUrl: new URL("fixtures/manifest.json", wasmBaseUrl).href,
    };

    // Dedicated Web Worker client with seamless main-thread fallback
    let worker = null;
    let fallbackEngine = null;
    let nextReqId = 1;
    const pendingReqs = new Map();

    function setupWorker() {
      try {
        const workerUrl = new URL("benchmark-worker.mjs", wasmBaseUrl).href;
        worker = new Worker(workerUrl, { type: "module" });
        worker.addEventListener("message", (ev) => {
          const msg = ev.data || {};
          const entry = pendingReqs.get(msg.id);
          if (!entry) return;
          if (msg.type === "progress") {
            if (entry.onProgress) entry.onProgress(msg.payload);
            return;
          }
          pendingReqs.delete(msg.id);
          if (msg.type === "error") {
            entry.reject(new Error(msg.payload?.message || "Worker error"));
          } else {
            entry.resolve(msg.payload);
          }
        });
        worker.addEventListener("error", () => {
          const failedWorker = worker;
          worker = null;
          try {
            if (failedWorker) failedWorker.terminate();
          } catch {
            // ignore terminate errors
          }
          const queued = [...pendingReqs.values()];
          pendingReqs.clear();
          for (const item of queued) {
            runFallback(item.type, item.payload, item.onProgress).then(
              item.resolve,
              item.reject
            );
          }
        });
      } catch {
        worker = null;
      }
    }

    function callWorker(type, payload, onProgress) {
      if (!worker) {
        return runFallback(type, payload, onProgress);
      }
      return new Promise((resolve, reject) => {
        const id = nextReqId++;
        pendingReqs.set(id, { type, payload, resolve, reject, onProgress });
        worker.postMessage({ id, type, payload });
      });
    }

    async function runFallback(type, payload, onProgress) {
      if (!fallbackEngine) {
        let aotManifest = null;
        try {
          const r = await fetch(initUrls.aotManifestUrl);
          if (r.ok) aotManifest = await r.json();
        } catch {
          aotManifest = null;
        }
        fallbackEngine = await PerfectHashWasmEngine.create({
          coreWasmSource: initUrls.coreWasmUrl,
          aotWasmSource: aotManifest ? initUrls.aotWasmUrl : null,
          aotManifest,
        });
      }
      if (type === "init") {
        return {
          abiVersion: fallbackEngine.E.PhWasmGetAbiVersion(),
          simd128Supported: fallbackEngine.simdSupported,
          hasAotFixtures: Boolean(fallbackEngine.aotInstance),
        };
      }
      if (type === "runSuite") {
        const cfg = { ...payload.config };
        if (cfg.bundledFileUrl && !cfg.rawKeyBytes) {
          const resp = await fetch(cfg.bundledFileUrl);
          if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching dataset`);
          cfg.rawKeyBytes = new Uint8Array(await resp.arrayBuffer());
        }
        return fallbackEngine.runBenchmarkSuite(cfg, onProgress);
      }
      throw new Error(`Unknown command ${type}`);
    }

    // On Android Chrome / Edge / Samsung Internet, User-Agent Reduction freezes
    // navigator.userAgent to "Android 10; K"; query User-Agent Client Hints to
    // populate the real hardware model (e.g. "Pixel 9 Pro (Android 15)") automatically.
    if (
      !state.deviceEditedByUser &&
      navigator.userAgentData &&
      typeof navigator.userAgentData.getHighEntropyValues === "function"
    ) {
      navigator.userAgentData
        .getHighEntropyValues(["model", "platform", "platformVersion"])
        .then((hints) => {
          if (state.deviceEditedByUser) return;
          const model = String(hints?.model || "").trim();
          if (model) {
            const verMajor = String(hints?.platformVersion || "")
              .trim()
              .split(".")[0];
            const plat = String(hints?.platform || envInfo.os).trim();
            const osTag =
              verMajor && verMajor !== "0" ? `${plat} ${verMajor}` : plat;
            state.deviceName = `${model} (${osTag})`;
            const devEl = host.querySelector("#phb-device");
            if (devEl && !state.running) {
              devEl.value = state.deviceName;
            }
          }
        })
        .catch(() => {});
    }

    setupWorker();
    callWorker("init", initUrls)
      .then((info) => {
        state.workerReady = true;
        state.simdSupported = Boolean(info.simd128Supported);
        state.hasAotFixtures = Boolean(info.hasAotFixtures);
        render();
      })
      .catch((err) => {
        state.error = `WASM initialization error: ${err.message}`;
        render();
      });

    function syncUrlQuery() {
      const next = new URL(window.location.href);
      next.searchParams.set("dataset", state.datasetId);
      next.searchParams.set(
        "hash",
        HASH_CATALOG.find((h) => h.id === state.hashFunctionId)?.name || "XorShiftMultiplyRX"
      );
      next.searchParams.set("layout", state.layoutId);
      next.searchParams.set("preset", state.presetId);
      next.searchParams.set("suite", state.suiteMode);
      if (state.solveCapEditedByUser) {
        next.searchParams.set("attempts", String(state.maxSolveAttempts));
      } else {
        next.searchParams.delete("attempts");
      }
      window.history.replaceState(null, "", next.toString());
    }

    function sweepUnavailableReason() {
      if (state.datasetId === "custom" && state.customUpload) {
        const up = state.customUpload;
        if (up.kind === "bundle") {
          if (!up.header || up.header.keysPayloadBytes === 0) {
            return "Bundle omits embedded keys; upload .keys/.txt or pack with --include-keys to sweep all 6 hashes.";
          }
          if (up.header.algorithmId === 2 && up.keyBits === 64) {
            return "CompactPilot 64-bit bundle; select Tier Matrix or a 32-bit/downsized key set to sweep Chm01 hashes.";
          }
        }
        return "";
      }
      const ds = BUNDLED_DATASETS.find((d) => d.id === state.datasetId);
      if (ds && ds.pilotOnly) {
        return "Full-entropy 100K 64-bit workload targets CompactPilot MPHF (no 32-bit Chm01 DownsizeBitmap); use Tier Matrix.";
      }
      return "";
    }

    function buildSingleRunConfig(overrideHashId = null) {
      const effectiveHashId = overrideHashId || state.hashFunctionId;
      if (state.datasetId === "custom" && state.customUpload) {
        const up = state.customUpload;
        // During a 6-hash sweep on a .phwasm bundle with embedded keys, extract
        // the embedded keys so each hash function is genuinely solved and timed!
        if (overrideHashId !== null && up.kind === "bundle" && up.header?.keysPayloadBytes > 0) {
          const keysStart = 136 + up.header.tablePayloadBytes;
          const embeddedKeys = up.bundleBytes.slice(
            keysStart,
            keysStart + up.header.keysPayloadBytes
          );
          return {
            datasetId: "custom",
            datasetLabel: up.fileName,
            keyBits: up.keyBits,
            bundleBytes: null,
            rawKeyBytes: embeddedKeys,
            hashFunctionId: effectiveHashId,
            layoutId: state.layoutId,
            presetId: state.presetId,
            maxSolveAttempts: state.maxSolveAttempts,
            mode: state.contractMode,
          };
        }
        return {
          datasetId: "custom",
          datasetLabel: up.fileName,
          keyBits: up.keyBits,
          bundleBytes: up.kind === "bundle" ? up.bundleBytes : null,
          rawKeyBytes: up.kind === "keys" ? up.rawBytes : null,
          hashFunctionId: effectiveHashId,
          layoutId: state.layoutId,
          presetId: state.presetId,
          maxSolveAttempts: state.maxSolveAttempts,
          mode: state.contractMode,
        };
      }

      const ds =
        BUNDLED_DATASETS.find((d) => d.id === state.datasetId) ||
        BUNDLED_DATASETS[0];
      if (ds.kind === "bundled_keys") {
        return {
          datasetId: ds.id,
          datasetLabel: ds.label,
          bundledFileUrl: new URL(ds.file, wasmBaseUrl).href,
          keyBits: ds.keyBits,
          pinnedClassicSeeds: ds.pinnedClassicSeeds || {},
          pinnedSeedsByLayout: ds.pinnedSeedsByLayout || {},
          hashFunctionId: effectiveHashId,
          layoutId: state.layoutId,
          presetId: state.presetId,
          maxSolveAttempts: state.maxSolveAttempts,
          mode: state.contractMode,
        };
      }

      return {
        datasetId: ds.id,
        datasetLabel: ds.label,
        keyBits: ds.keyBits,
        syntheticCount: ds.count,
        syntheticSeed: String(ds.seed),
        downsizeFriendly: Boolean(ds.downsizeFriendly),
        pilotOnly: Boolean(ds.pilotOnly),
        hashFunctionId: effectiveHashId,
        layoutId: state.layoutId,
        presetId: state.presetId,
        maxSolveAttempts: state.maxSolveAttempts,
        mode: state.contractMode,
      };
    }

    async function handleRun() {
      if (state.running) return;
      if (state.suiteMode === "hash_sweep" && sweepUnavailableReason()) {
        state.suiteMode = "tier_matrix";
      }
      state.running = true;
      state.error = null;
      state.toast = "";
      state.report = null;
      state.hashSweepReports = null;
      state.sweepChmTables = {};
      if (state.contractMode === "latency") {
        state.chartMetric = "latency";
      } else if (state.chartMetric === "latency" && state.contractMode === "throughput") {
        state.chartMetric = "throughput";
      }
      syncUrlQuery();
      render();

      try {
        if (state.suiteMode === "tier_matrix") {
          const cfg = buildSingleRunConfig();
          const report = await callWorker(
            "runSuite",
            { init: initUrls, config: cfg },
            (prog) => {
              state.progress = prog;
              updateProgressDom();
            }
          );
          state.report = report;
          if (report.chmTable) {
            const solvedHash = HASH_CATALOG.find(
              (h) => h.name === report.chmTable.hashName
            );
            if (solvedHash) state.codeHashId = solvedHash.id;
            if (LAYOUT_CATALOG[report.configuration?.layoutId]) {
              state.codeLayoutId = report.configuration.layoutId;
            }
          } else if (report.compactPilotTable) {
            state.codeTierId = "compact_pilot_wasm";
          }
        } else {
          // 6-Hash Family Sweep across all curated good hashes!
          const sweepRows = [];
          const budgetExhaustedHashes = [];
          const otherSkippedHashes = [];
          let baseReport = null;
          for (let i = 0; i < HASH_CATALOG.length; i++) {
            const h = HASH_CATALOG[i];
            const needExtras = !baseReport;
            const cfg = {
              ...buildSingleRunConfig(h.id),
              enableBaselines: needExtras,
              enableCompactPilot: needExtras,
            };
            let subReport;
            try {
              subReport = await callWorker(
                "runSuite",
                { init: initUrls, config: cfg },
                (prog) => {
                  const overallPct = Math.round(
                    ((i + (prog.percent || 0) / 100) / HASH_CATALOG.length) * 100
                  );
                  state.progress = {
                    phase: prog.phase,
                    percent: overallPct,
                    detail: `[${i + 1}/${HASH_CATALOG.length} ${h.name}] ${prog.detail}`,
                  };
                  updateProgressDom();
                }
              );
            } catch (hashErr) {
              const msg = hashErr && hashErr.message ? hashErr.message : String(hashErr);
              if (
                /cancelled|out of .*memory|verification failed|mismatch|corrupt/i.test(
                  msg
                )
              ) {
                throw hashErr;
              }
              if (/solve budget exhausted/i.test(msg)) {
                budgetExhaustedHashes.push(h.name);
              } else {
                otherSkippedHashes.push(`${h.name} (${msg})`);
              }
              continue;
            }
            if (!baseReport) baseReport = subReport;
            if (subReport.configuration?.chmSkippedReason && !subReport.chmTable) {
              const reason = subReport.configuration.chmSkippedReason;
              if (/solve budget exhausted/i.test(reason)) {
                budgetExhaustedHashes.push(h.name);
              } else {
                otherSkippedHashes.push(`${h.name} (${reason})`);
              }
              continue;
            }
            // Pick fastest Chm01 tier (RawDog SIMD128 or RawDog Scalar or Generic)
            if (subReport.chmTable) {
              state.sweepChmTables[h.id] = subReport.chmTable;
            }
            const bestChm =
              subReport.results.find((r) => r.id === "rawdog_wasm_simd128") ||
              subReport.results.find((r) => r.id === "rawdog_wasm_scalar") ||
              subReport.results.find((r) => r.id === "generic_wasm_chm01");
            if (bestChm) {
              sweepRows.push({
                ...bestChm,
                id: `sweep_${h.name}`,
                sweepHashId: h.id,
                sweepBaseTierId: bestChm.id,
                label: `${h.name} (${bestChm.shortLabel})`,
                shortLabel: `${h.name}`,
                solveAttempts: subReport.chmTable?.solveAttempts || 1,
              });
            }
          }
          if (!baseReport) {
            const firstErr =
              otherSkippedHashes[0] ||
              (budgetExhaustedHashes.length > 0
                ? `${budgetExhaustedHashes.join(", ")} exhausted ${state.maxSolveAttempts} fixed-size solve attempts`
                : "6-hash sweep produced no results.");
            throw new Error(`No hash succeeded in sweep: ${firstErr}`);
          }
          const extras = baseReport.results.filter(
            (r) => r.family !== "perfecthash_chm"
          );
          const combined = [...sweepRows, ...extras];
          const jsMapRow = combined.find((r) => r.id === "baseline_js_map");
          for (const r of combined) {
            if (r.throughput && jsMapRow?.throughput) {
              r.throughput.speedupVsJsMap = Number(
                (
                  jsMapRow.throughput.medianNsPerKey /
                  r.throughput.medianNsPerKey
                ).toFixed(2)
              );
            }
          }
          let sweepSkipNote = baseReport.configuration.chmSkippedReason || null;
          if (budgetExhaustedHashes.length > 0 || otherSkippedHashes.length > 0) {
            const parts = [];
            if (budgetExhaustedHashes.length > 0) {
              const isClusteredPeDataset =
                (state.datasetId === "hologram-31016" ||
                  state.datasetId === "mshtml-37209") &&
                state.layoutId !== "classic";
              const algebraWhy = isClusteredPeDataset
                ? " — these real Windows binary offsets contain tightly clustered, evenly spaced addresses (+2/+4 bytes) that form colliding graph loops at compact 2.10N FastRange sizing under simpler multiply/rotate hashes; XorShiftMultiplyRX and MultiplyXorShiftMultiplyRX fold upper bits downward first (x ^ (x >> r)) to break that pattern in 1–4 attempts."
                : " — try increasing Solve Budget (MaxSolveAttempts) or switching Chm01 Graph Layout.";
              parts.push(
                `Exhausted fixed-size solve budget (${state.maxSolveAttempts.toLocaleString()} attempts) on ${budgetExhaustedHashes.join(
                  ", "
                )}${algebraWhy}`
              );
            }
            if (otherSkippedHashes.length > 0) {
              parts.push(`Skipped: ${otherSkippedHashes.join(" · ")}`);
            }
            sweepSkipNote = parts.join(" ");
          }
          state.report = {
            ...baseReport,
            suiteMode: "hash_sweep",
            sweepExhaustedCount: budgetExhaustedHashes.length,
            configuration: {
              ...baseReport.configuration,
              chmSkippedReason: sweepSkipNote,
            },
            results: combined,
          };
        }
      } catch (err) {
        state.error = err && err.message ? err.message : String(err);
      } finally {
        state.running = false;
        state.progress = null;
        render();
      }
    }

    function handleCancel() {
      if (worker) {
        const activeWorker = worker;
        worker = null;
        try {
          activeWorker.postMessage({ type: "abort" });
          activeWorker.terminate();
        } catch {
          // ignore
        }
        const queued = [...pendingReqs.values()];
        pendingReqs.clear();
        for (const item of queued) {
          item.reject(new Error("Benchmark cancelled."));
        }
        setupWorker();
        if (worker) {
          callWorker("init", initUrls).catch(() => {});
        }
      } else if (fallbackEngine) {
        fallbackEngine.abort();
      }
    }

    async function handleFileUpload(file) {
      if (!file) return;
      try {
        const buf = await file.arrayBuffer();
        const parsed = parseKeysOrBundle(buf, { fileName: file.name });
        state.customUpload = parsed;
        state.datasetId = "custom";
        if (parsed.kind === "bundle" && parsed.header) {
          if (parsed.header.algorithmId === 1) {
            if (HASH_CATALOG.some((h) => h.id === parsed.header.hashFunctionId)) {
              state.hashFunctionId = parsed.header.hashFunctionId;
              state.codeHashId = parsed.header.hashFunctionId;
            }
            const inferredLayout = layoutFromFlags(parsed.header.flags);
            if (inferredLayout && inferredLayout.id) {
              state.layoutId = inferredLayout.id;
              state.codeLayoutId = inferredLayout.id;
            }
          } else if (parsed.header.algorithmId === 2) {
            state.codeTierId = "compact_pilot_wasm";
          }
        }
        if (state.suiteMode === "hash_sweep" && sweepUnavailableReason()) {
          state.suiteMode = "tier_matrix";
        }
        if (!state.solveCapEditedByUser) {
          state.maxSolveAttempts = recommendedSolveAttempts(
            state.suiteMode,
            state.hashFunctionId
          );
        }
        state.error = null;
        state.toast = `Loaded ${file.name} (${parsed.count.toLocaleString()} × ${parsed.keyBits}-bit keys)`;
      } catch (err) {
        state.error = `File load error: ${err.message}`;
      }
      render();
    }

    let toastTimer = null;
    function showToast(text) {
      state.toast = text;
      const toastEl = host.querySelector("[data-phb-toast]");
      if (toastEl) {
        toastEl.textContent = text;
        toastEl.hidden = !text;
      }
      if (toastTimer) clearTimeout(toastTimer);
      toastTimer = setTimeout(() => {
        if (state.toast === text) {
          state.toast = "";
          const el = host.querySelector("[data-phb-toast]");
          if (el) {
            el.textContent = "";
            el.hidden = true;
          }
        }
      }, 3200);
    }

    async function handleShare() {
      if (!state.report) return;
      const meta = {
        deviceName: state.deviceName,
        os: envInfo.os,
        browserEngine: envInfo.browserEngine,
      };
      const md = formatMarkdownSummary(state.report, meta);
      const csvPayload = formatLeaderboardCsv(state.report, meta);

      if (navigator.share) {
        const shareTitle = `PerfectHash WASM Benchmark — ${state.deviceName}`;
        const mdWithUrl = `${md}\nBenchmark URL: ${window.location.href}\n`;
        if (typeof File === "function" && navigator.canShare) {
          try {
            // text/csv is on Chromium Android & iOS Safari's Web Share file allowlist
            const csvFile = new File(
              [csvPayload],
              "perfecthash-wasm-results.csv",
              { type: "text/csv" }
            );
            if (navigator.canShare({ files: [csvFile] })) {
              await navigator.share({
                title: shareTitle,
                text: mdWithUrl,
                files: [csvFile],
              });
              showToast("Shared benchmark summary & results.csv!");
              return;
            }
          } catch (err) {
            if (err && err.name === "AbortError") return;
          }
        }
        try {
          await navigator.share({
            title: shareTitle,
            text: md,
            url: window.location.href,
          });
          showToast("Shared benchmark summary!");
          return;
        } catch (err) {
          if (err && err.name === "AbortError") return;
        }
      }
      await handleCopyMarkdown();
    }

    async function handleCopyMarkdown() {
      if (!state.report) return;
      const md = formatMarkdownSummary(state.report, {
        deviceName: state.deviceName,
        os: envInfo.os,
        browserEngine: envInfo.browserEngine,
      });
      try {
        if (!navigator.clipboard || !navigator.clipboard.writeText) {
          throw new Error("Clipboard API unavailable");
        }
        await navigator.clipboard.writeText(md);
        showToast("Copied Markdown table to clipboard!");
      } catch {
        downloadBlob("perfecthash-benchmark.md", "text/markdown", md);
        showToast("Downloaded Markdown summary!");
      }
    }

    function updateProgressDom() {
      const fill = host.querySelector("[data-phb-prog-fill]");
      const text = host.querySelector("[data-phb-prog-text]");
      const pctEl = host.querySelector("[data-phb-prog-pct]");
      if (fill && state.progress) {
        const pct = Math.max(2, Math.min(100, state.progress.percent || 0));
        fill.style.width = `${pct}%`;
        if (text) text.textContent = state.progress.detail || "Running...";
        if (pctEl) pctEl.textContent = `${pct}%`;
      }
    }

    function renderResultsSection() {
      const rep = state.report;
      if (!rep || !Array.isArray(rep.results) || rep.results.length === 0) {
        return "";
      }

      const tpRows = rep.results
        .filter((r) => r.throughput)
        .sort((a, b) => a.throughput.medianNsPerKey - b.throughput.medianNsPerKey);
      const latRows = rep.results
        .filter((r) => r.latency)
        .sort((a, b) => a.latency.medianNsPerLookup - b.latency.medianNsPerLookup);
      const bestTp = tpRows[0] || null;
      const bestLat = latRows[0] || null;
      const peakTp =
        [...tpRows].sort(
          (a, b) => a.throughput.minNsPerKey - b.throughput.minNsPerKey
        )[0] || null;
      const peakLat =
        [...latRows].sort(
          (a, b) => a.latency.minNsPerLookup - b.latency.minNsPerLookup
        )[0] || null;
      const pilotRow = rep.results.find((r) => r.family === "perfecthash_pilot");
      const rawdogRow = rep.results.find((r) => r.id.startsWith("rawdog_wasm_"));
      const maxDrift = Math.max(...rep.results.map((r) => Math.abs(r.driftPct || 0)));

      // Active chart bars
      let metricRows = [...rep.results];
      let maxBarVal = 1;
      let chartTitle = "";

      if (state.chartMetric === "latency" && bestLat) {
        metricRows = latRows;
        maxBarVal = Math.max(...metricRows.map((r) => r.latency.medianNsPerLookup));
        chartTitle = "Dependent Pointer-Chasing Latency (median & best ns/lookup — lower is faster)";
      } else if (state.chartMetric === "footprint") {
        metricRows = [...rep.results].sort((a, b) => a.bitsPerKey - b.bitsPerKey);
        maxBarVal = Math.max(...metricRows.map((r) => r.bitsPerKey));
        chartTitle = "Table Memory Footprint (bits/key — lower is more compact)";
      } else {
        metricRows = tpRows;
        maxBarVal = Math.max(
          ...metricRows.map((r) => (r.throughput ? r.throughput.medianNsPerKey : 0))
        );
        chartTitle = "Streaming Batch Lookup Throughput (median & best ns/key — lower is faster)";
      }

      const barsHtml = metricRows
        .map((row) => {
          let val = 0;
          let mainText = "";
          let subText = "";
          if (state.chartMetric === "latency" && row.latency) {
            val = row.latency.medianNsPerLookup;
            mainText = `${val.toFixed(2)} ns`;
            subText = `best ${row.latency.minNsPerLookup.toFixed(2)} ns · ${row.latency.mopsPerSec.toFixed(1)} Mops/s (IQR ${row.latency.iqrNsPerLookup.toFixed(2)} ns)`;
          } else if (state.chartMetric === "footprint") {
            val = row.bitsPerKey;
            mainText = `${val.toFixed(2)} bpk`;
            subText = formatBytes(row.tableBytes);
          } else if (row.throughput) {
            val = row.throughput.medianNsPerKey;
            mainText = `${val.toFixed(2)} ns/key`;
            const peakMk =
              row.throughput.peakMkeysPerSec ??
              1000 / Math.max(row.throughput.minNsPerKey, 1e-6);
            const vsMap = row.throughput.speedupVsJsMap
              ? ` · ${row.throughput.speedupVsJsMap.toFixed(1)}x vs JS Map`
              : "";
            subText = `best ${row.throughput.minNsPerKey.toFixed(2)} ns · ${row.throughput.mkeysPerSec.toFixed(0)} Mkeys/s (peak ${peakMk.toFixed(0)})${vsMap}`;
          }
          const pct = Math.max(3, Math.min(100, (val / (maxBarVal || 1)) * 100));
          const fillClass =
            row.family === "perfecthash_pilot"
              ? "ph-bench-bar-fill-pilot"
              : row.family === "perfecthash_chm"
                ? "ph-bench-bar-fill-chm"
                : "ph-bench-bar-fill-baseline";

          return `
            <div class="ph-bench-bar-row">
              <div class="ph-bench-bar-meta">
                <span class="ph-bench-bar-name">
                  ${escapeHtml(row.label)}
                  <span class="ph-bench-bar-tag">${escapeHtml(row.isa)}</span>
                  <button type="button" class="ph-bench-code-jump" data-phb-jump-code="${escapeHtml(
                    row.id
                  )}" title="View syntax-highlighted kernel code">&lt;/&gt; Code</button>
                </span>
                <span class="ph-bench-bar-num">
                  ${escapeHtml(mainText)}
                  <span class="ph-bench-bar-num-sub">${escapeHtml(subText)}</span>
                </span>
              </div>
              <div class="ph-bench-bar-track">
                <div class="ph-bench-bar-fill ${fillClass}" style="width:${pct.toFixed(1)}%"></div>
              </div>
            </div>
          `;
        })
        .join("");

      const tableRowsHtml = rep.results
        .map((r) => {
          const tpBest = r.throughput ? r.throughput.minNsPerKey.toFixed(2) : "—";
          const tpMed = r.throughput ? r.throughput.medianNsPerKey.toFixed(2) : "—";
          const tpIqr = r.throughput
            ? `${r.throughput.q1NsPerKey.toFixed(2)}–${r.throughput.q3NsPerKey.toFixed(2)}`
            : "—";
          const peakMk = r.throughput
            ? (r.throughput.peakMkeysPerSec ??
              1000 / Math.max(r.throughput.minNsPerKey, 1e-6))
            : 0;
          const mk = r.throughput
            ? `${r.throughput.mkeysPerSec.toFixed(1)} / ${peakMk.toFixed(1)}`
            : "—";
          const latMedBest = r.latency
            ? `${r.latency.medianNsPerLookup.toFixed(2)} / ${r.latency.minNsPerLookup.toFixed(2)}`
            : "—";
          const vsMap =
            r.throughput && r.throughput.speedupVsJsMap
              ? `${r.throughput.speedupVsJsMap.toFixed(2)}x`
              : "—";
          const buildNote =
            r.jitWarmUs > 0
              ? `JIT ${r.jitWarmUs.toFixed(0)} µs (${r.jitBytes} B)`
              : r.solveMs > 0
                ? `Solve ${r.solveMs.toFixed(1)} ms`
                : "Precompiled";
          const footprintText = r.estimatedFootprint
            ? `~${formatBytes(r.tableBytes)} est. (~${r.bitsPerKey.toFixed(0)} bpk)`
            : `${formatBytes(r.tableBytes)} (${r.bitsPerKey.toFixed(2)} bpk)`;
          return `
            <tr>
              <td>
                <strong>${escapeHtml(r.shortLabel)}</strong>
                <button type="button" class="ph-bench-code-jump" data-phb-jump-code="${escapeHtml(
                  r.id
                )}" title="Inspect variant code">&lt;/&gt;</button>
              </td>
              <td>${escapeHtml(footprintText)}</td>
              <td><strong>${tpBest}</strong></td>
              <td><strong>${tpMed}</strong></td>
              <td>${tpIqr}</td>
              <td>${mk}</td>
              <td>${latMedBest}</td>
              <td>${vsMap}</td>
              <td>${escapeHtml(buildNote)}</td>
              <td><code>0x${(r.checksum >>> 0).toString(16).padStart(8, "0")}</code></td>
            </tr>
          `;
        })
        .join("");

      const offerClassicAllSix =
        rep.suiteMode === "hash_sweep" &&
        (rep.sweepExhaustedCount || 0) > 0 &&
        state.layoutId !== "classic" &&
        (state.datasetId === "hologram-31016" || state.datasetId === "mshtml-37209");

      const skippedBanner = rep.configuration.chmSkippedReason
        ? `<div class="ph-bench-alert">
            <div><strong>Benchmark note:</strong> ${escapeHtml(
              rep.configuration.chmSkippedReason
            )}</div>
            ${
              offerClassicAllSix
                ? `<div class="ph-bench-alert-actions">
                    <button type="button" class="ph-bench-alert-btn" data-phb-action="switch-classic-sweep">
                      Switch to Classic Power-of-Two Layout &amp; Compare All 6 Hashes
                    </button>
                  </div>`
                : ""
            }
          </div>`
        : "";

      return `
        ${skippedBanner}
        <div class="ph-bench-kpis">
          <div class="ph-bench-kpi">
            <div class="ph-bench-kpi-label">Fastest Lookup (Median · Best)</div>
            <div class="ph-bench-kpi-value">${
              bestTp
                ? `${bestTp.throughput.medianNsPerKey.toFixed(2)} ns/key`
                : bestLat
                  ? `${bestLat.latency.medianNsPerLookup.toFixed(2)} ns`
                  : "—"
            }</div>
            <div class="ph-bench-kpi-sub">${
              bestTp && peakTp
                ? `${escapeHtml(bestTp.shortLabel)} · Best ${peakTp.throughput.minNsPerKey.toFixed(2)} ns/key (${
                    peakTp.id !== bestTp.id
                      ? `${escapeHtml(peakTp.shortLabel)}, `
                      : ""
                  }${(
                    peakTp.throughput.peakMkeysPerSec ??
                    1000 / Math.max(peakTp.throughput.minNsPerKey, 1e-6)
                  ).toFixed(0)} Mkeys/s peak)`
                : bestLat && peakLat
                  ? `${escapeHtml(bestLat.shortLabel)} · Best ${peakLat.latency.minNsPerLookup.toFixed(2)} ns (${
                      peakLat.id !== bestLat.id
                        ? `${escapeHtml(peakLat.shortLabel)}, `
                        : ""
                    }${(
                      peakLat.latency.peakMopsPerSec ??
                      1000 / Math.max(peakLat.latency.minNsPerLookup, 1e-6)
                    ).toFixed(1)} Mops/s peak)`
                  : ""
            }</div>
          </div>
          <div class="ph-bench-kpi">
            <div class="ph-bench-kpi-label">Speedup vs JS Map</div>
            <div class="ph-bench-kpi-value">${
              bestTp && bestTp.throughput.speedupVsJsMap
                ? `${bestTp.throughput.speedupVsJsMap.toFixed(2)}x`
                : bestLat && bestLat.latency.speedupVsJsMap
                  ? `${bestLat.latency.speedupVsJsMap.toFixed(2)}x`
                  : "—"
            }</div>
            <div class="ph-bench-kpi-sub">${
              bestLat && peakLat
                ? peakLat.id === bestLat.id
                  ? `Latency (${escapeHtml(bestLat.shortLabel)}): ${bestLat.latency.medianNsPerLookup.toFixed(2)} ns med · ${bestLat.latency.minNsPerLookup.toFixed(2)} ns best`
                  : `Latency: ${bestLat.latency.medianNsPerLookup.toFixed(2)} ns med (${escapeHtml(bestLat.shortLabel)}) · ${peakLat.latency.minNsPerLookup.toFixed(2)} ns best (${escapeHtml(peakLat.shortLabel)})`
                : `${rep.configuration.samples} interleaved AB/BA passes`
            }</div>
          </div>
          <div class="ph-bench-kpi">
            <div class="ph-bench-kpi-label">Smallest MPHF</div>
            <div class="ph-bench-kpi-value">${
              pilotRow
                ? `${pilotRow.bitsPerKey.toFixed(2)} bits/key`
                : rep.chmTable
                  ? `${rep.chmTable.bitsPerKey.toFixed(2)} bpk`
                  : "—"
            }</div>
            <div class="ph-bench-kpi-sub">${
              pilotRow
                ? `CompactPilot · ${formatBytes(pilotRow.tableBytes)} (solved in ${pilotRow.solveMs} ms)`
                : rep.chmTable
                  ? `${formatBytes(rep.chmTable.tableBytes)} Chm01 table`
                  : ""
            }</div>
          </div>
          <div class="ph-bench-kpi">
            <div class="ph-bench-kpi-label">RawDog-WASM JIT &amp; Drift</div>
            <div class="ph-bench-kpi-value">${
              rawdogRow
                ? `${rawdogRow.jitWarmUs.toFixed(0)} µs JIT`
                : `±${maxDrift.toFixed(1)}% drift`
            }</div>
            <div class="ph-bench-kpi-sub">${
              rawdogRow
                ? `${rawdogRow.jitBytes} B .wasm · AB/BA drift ≤ ${maxDrift.toFixed(1)}%`
                : rep.dataset.keysVerified === false
                  ? `${rep.dataset.numberOfKeys.toLocaleString()} synthetic probes (keyless bundle)`
                  : `${rep.dataset.numberOfKeys.toLocaleString()} keys verified`
            }</div>
          </div>
        </div>

        <div class="ph-bench-results-box">
          <div class="ph-bench-chart-header">
            <h3 class="ph-bench-chart-title">${escapeHtml(chartTitle)}</h3>
            <div class="ph-bench-metric-pills" role="group" aria-label="Chart metric">
              ${
                tpRows.length > 0
                  ? `<button type="button" class="ph-bench-metric-pill" data-phb-metric="throughput" aria-pressed="${
                      state.chartMetric === "throughput"
                    }">Throughput (ns/key)</button>`
                  : ""
              }
              ${
                latRows.length > 0
                  ? `<button type="button" class="ph-bench-metric-pill" data-phb-metric="latency" aria-pressed="${
                      state.chartMetric === "latency"
                    }">Latency (ns)</button>`
                  : ""
              }
              <button type="button" class="ph-bench-metric-pill" data-phb-metric="footprint" aria-pressed="${
                state.chartMetric === "footprint"
              }">Footprint (bpk)</button>
            </div>
          </div>

          <div class="ph-bench-bars">
            ${barsHtml}
          </div>

          <div class="ph-bench-table-wrap">
            <table class="ph-bench-table">
              <thead>
                <tr>
                  <th>Tier / Engine</th>
                  <th>Table Footprint</th>
                  <th>Best (ns/key)</th>
                  <th>Median (ns/key)</th>
                  <th>IQR (Q1–Q3)</th>
                  <th>Mkeys/s (Med / Peak)</th>
                  <th>Latency Med / Best (ns)</th>
                  <th>vs JS Map</th>
                  <th>Compile / Solve</th>
                  <th>Checksum</th>
                </tr>
              </thead>
              <tbody>
                ${tableRowsHtml}
              </tbody>
            </table>
          </div>

          <div class="ph-bench-export-bar">
            <button type="button" class="ph-bench-secondary-btn" data-phb-action="share">
              ${envInfo.canShare ? "Share (iOS / Device Sheet)" : "Share / Copy Summary"}
            </button>
            <button type="button" class="ph-bench-secondary-btn" data-phb-action="copy-md">
              Copy Markdown
            </button>
            <button type="button" class="ph-bench-secondary-btn" data-phb-action="dl-json">
              Download JSON
            </button>
            <button type="button" class="ph-bench-secondary-btn" data-phb-action="dl-csv">
              Download Leaderboard CSV
            </button>
            <span class="ph-bench-toast" data-phb-toast role="status" ${
              state.toast ? "" : "hidden"
            }>${escapeHtml(state.toast)}</span>
          </div>
        </div>
      `;
    }

    function resolveActiveDatasetInfo() {
      if (state.datasetId === "custom" && state.customUpload) {
        return {
          id: "custom",
          label: state.customUpload.fileName,
          numberOfKeys: state.customUpload.count || 31016,
          keyBits: state.customUpload.keyBits || 32,
          pinnedSeedsByLayout: {},
          pinnedClassicSeeds: {},
        };
      }
      const ds =
        BUNDLED_DATASETS.find((d) => d.id === state.datasetId) ||
        BUNDLED_DATASETS[0];
      return {
        id: ds.id,
        label: ds.label,
        numberOfKeys: ds.expectedCount || ds.count || 31016,
        keyBits: ds.keyBits || 32,
        pinnedSeedsByLayout: ds.pinnedSeedsByLayout || {},
        pinnedClassicSeeds: ds.pinnedClassicSeeds || {},
      };
    }

    function getMatchingLiveReport(dsInfo) {
      const rep = state.report;
      if (!rep || !rep.dataset) return null;
      if (dsInfo.id === "custom") {
        return rep.dataset.label === dsInfo.label ? rep : null;
      }
      return rep.dataset.id === dsInfo.id ? rep : null;
    }

    function resolveChmCodeGeometry(hashId, layoutId) {
      const dsInfo = resolveActiveDatasetInfo();
      const liveRep = getMatchingLiveReport(dsInfo);
      const hashMeta =
        HASH_CATALOG.find((h) => h.id === hashId) || HASH_CATALOG[4];
      const layoutMeta =
        LAYOUT_CATALOG[layoutId] || LAYOUT_CATALOG.fastrange;
      const flags = layoutMeta.flags >>> 0;
      const isCacheSkew = (flags & 8) !== 0;
      const isFastRange = (flags & 2) !== 0 || isCacheSkew;
      const isBipartite = (flags & 1) !== 0 || isFastRange;

      // Check whether we have a live-solved Chm01 descriptor for (dsInfo, hashId, layoutId).
      let liveChm = null;
      if (liveRep) {
        const repLayoutId = liveRep.configuration?.layoutId;
        if (repLayoutId === layoutMeta.id) {
          if (state.sweepChmTables && state.sweepChmTables[hashId]) {
            liveChm = state.sweepChmTables[hashId];
          } else if (
            liveRep.chmTable &&
            liveRep.chmTable.hashName === hashMeta.name
          ) {
            liveChm = liveRep.chmTable;
          }
        }
      }

      const n = liveChm ? liveChm.numberOfKeys : dsInfo.numberOfKeys;
      let bank1;
      let bank2;
      let totalElements;
      let assignedBytes;
      let hashShift;
      let hashMask;
      let indexMask;

      if (isFastRange) {
        assignedBytes = liveChm
          ? liveChm.assignedElementBytes
          : n <= 65536
            ? 2
            : 4;
        if (liveChm) {
          bank1 = liveChm.bank1Elements;
          bank2 = liveChm.bank2Elements;
          totalElements = liveChm.numberOfTableElements;
        } else {
          let half = alignUpU32(n + Math.floor((n + 19) / 20) + 8, 16);
          if (half < 16) half = 16;
          if (assignedBytes === 2) half = alignUpU32(half, 32);
          bank2 = half;
          bank1 = half;
          if (isCacheSkew) {
            const page = assignedBytes === 2 ? 2048 : 1024;
            const target = assignedBytes === 2 ? 1056 : 528;
            if (bank1 > 8 * page) {
              bank1 = (bank1 + ((target - bank1) & (page - 1))) >>> 0;
            }
          }
          totalElements = bank1 + bank2;
        }
        hashShift = 0;
        hashMask = 0;
        indexMask = assignedBytes === 2 ? 0x0000ffff : 0xffffffff;
      } else {
        const edges = n < 8 ? 8 : roundUpPow2U32(n);
        totalElements = liveChm ? liveChm.numberOfTableElements : (edges << 1) >>> 0;
        assignedBytes = liveChm
          ? liveChm.assignedElementBytes
          : totalElements - 1 <= 0xffff && edges <= 0x8000 && n <= 0x7fff
            ? 2
            : 4;
        if (isBipartite) {
          bank1 = liveChm ? liveChm.bank1Elements : totalElements >>> 1;
          bank2 = liveChm ? liveChm.bank2Elements : bank1;
          hashShift = 32 - ctz32(bank1);
          hashMask = (bank1 - 1) >>> 0;
        } else {
          bank1 = totalElements;
          bank2 = 0;
          hashShift = 32 - ctz32(totalElements);
          hashMask = (totalElements - 1) >>> 0;
        }
        indexMask = (edges - 1) >>> 0;
      }

      let seeds;
      if (liveChm && Array.isArray(liveChm.seeds)) {
        seeds = liveChm.seeds.map((v) => v >>> 0);
      } else {
        const pinned =
          dsInfo.pinnedSeedsByLayout?.[flags]?.[hashId] ||
          (flags === 0 ? dsInfo.pinnedClassicSeeds?.[hashId] : null);
        if (pinned) {
          seeds = pinned.map((v) => v >>> 0);
        } else {
          const b1 = isFastRange
            ? 11
            : hashId === 1
              ? Math.min(11, hashShift)
              : hashShift;
          const b2 = isFastRange
            ? 13
            : hashId === 1
              ? Math.min(7, hashShift)
              : 13;
          const b3 = 7;
          const s3 = ((b1 & 0x1f) | ((b2 & 0x1f) << 8) | ((b3 & 0x1f) << 16)) >>> 0;
          const need5 = hashId === 4 || hashId === 6;
          seeds = [
            0x9e3779b1,
            0x85ebca77,
            s3,
            need5 ? 0xc2b2ae3d : 0,
            need5 ? 0x27d4eb2f : 0,
          ];
        }
      }

      const b1 = seeds[2] & 0x1f;
      const b2 = (seeds[2] >>> 8) & 0x1f;
      const b3 = (seeds[2] >>> 16) & 0x1f;
      const tableBytes = totalElements * assignedBytes;
      const bitsPerKey = (tableBytes * 8) / Math.max(1, n);
      const bank1ByteOffset = 0x10000;
      const bank2ByteOffset = isBipartite
        ? bank1ByteOffset + bank1 * assignedBytes
        : bank1ByteOffset;
      const keyBits = liveRep?.dataset?.keyBits || dsInfo.keyBits;
      const downsizeHex =
        keyBits !== 64
          ? null
          : liveChm
            ? liveChm.downsizeBitmapHex || null
            : "0x07f800ff00ff07f8";

      return {
        isLive: Boolean(liveChm),
        dsInfo,
        hashId,
        hashName: hashMeta.name,
        hashSummary: hashMeta.summary,
        layoutId: layoutMeta.id,
        layoutLabel: layoutMeta.label,
        graphName: layoutMeta.graphName,
        flags,
        isFastRange,
        isBipartite,
        isCacheSkew,
        n,
        keyBits,
        bank1,
        bank2,
        totalElements,
        assignedBytes,
        elemTypeC: assignedBytes === 2 ? "uint16_t" : "uint32_t",
        elemShift: assignedBytes === 2 ? 1 : 2,
        wasmLoadOp: assignedBytes === 2 ? "i32.load16_u" : "i32.load",
        wasmLoadAlign: assignedBytes === 2 ? 2 : 4,
        hashShift,
        hashMask,
        indexMask,
        seeds,
        b1,
        b2,
        b3,
        tableBytes,
        bitsPerKey,
        bank1ByteOffset,
        bank2ByteOffset,
        downsizeHex,
        solveAttempts: liveChm?.solveAttempts || null,
        solveMs: liveChm?.solveMs ?? null,
      };
    }

    function hex32C(val) {
      return `0x${(val >>> 0).toString(16).toUpperCase().padStart(8, "0")}u`;
    }

    function hex32Wat(val) {
      return `0x${(val >>> 0).toString(16).toUpperCase().padStart(8, "0")}`;
    }

    function emitAotC11Sample(g) {
      const s1 = hex32C(g.seeds[0]);
      const s2 = hex32C(g.seeds[1]);
      const s4 = hex32C(g.seeds[3]);
      const s5 = hex32C(g.seeds[4]);
      const hMask = hex32C(g.hashMask);
      const iMask = hex32C(g.indexMask);
      const fnSuffix = `${g.hashName}_${g.graphName}`;
      const tblName = `PhAotAssigned_${fnSuffix}`;
      const needRotr =
        g.hashId === 1
          ? g.isFastRange
          : g.hashId === 3 || g.hashId === 4;

      const lines = [
        `// Ahead-of-time C11 lookup compiled with:`,
        `//   clang --target=wasm32-unknown-unknown -std=c11 -O3 -msimd128 -mbulk-memory -nostdlib`,
        `// Layout: ${g.graphName} (${g.totalElements.toLocaleString()} x ${g.elemTypeC} = ${formatBytes(g.tableBytes)}, ${g.bitsPerKey.toFixed(2)} bits/key)`,
        `static const ${g.elemTypeC} ${tblName}[${g.totalElements}u] = { /* solved vertex weights */ };`,
        "",
      ];

      if (needRotr) {
        lines.push(
          "PH_AOT_INLINE",
          "uint32_t",
          "PhAotRotr32(",
          "    _In_ uint32_t Value,",
          "    _In_ uint32_t Shift",
          "    )",
          "{",
          "    return (Value >> Shift) | (Value << (32u - Shift));",
          "}",
          ""
        );
      }

      if (g.keyBits === 64) {
        const bmDesc = g.downsizeHex
          ? `DownsizeBitmap = ${g.downsizeHex}ULL`
          : "Low 32 bits already injective (Key = (uint32_t)RawKey)";
        lines.push(
          `// Injective 64-bit -> 32-bit projection (${bmDesc})`,
          "PH_AOT_INLINE",
          "uint32_t",
          `PhAotIndex64_${fnSuffix}(`,
          "    _In_ uint64_t RawKey",
          "    )",
          "{",
          "    uint32_t Key;"
        );
      } else {
        lines.push(
          "PH_AOT_INLINE",
          "uint32_t",
          `PhAotIndex32_${fnSuffix}(`,
          "    _In_ uint32_t Key",
          "    )",
          "{"
        );
      }

      const downsizeStmtC = g.downsizeHex
        ? `    Key = PhWasmExtractBits64(RawKey, ${g.downsizeHex.toUpperCase()}ULL);`
        : "    Key = (uint32_t)RawKey;";

      if (g.isFastRange) {
        if (g.hashId === 6) {
          lines.push("    uint32_t P1;", "    uint32_t P2;");
        }
        lines.push("    uint32_t U1;", "    uint32_t U2;", "    uint32_t V1;", "    uint32_t V2;", "");
        if (g.keyBits === 64) {
          lines.push(downsizeStmtC);
        }
        if (g.hashId === 1) {
          lines.push(
            `    U1 = PhAotRotr32(Key * ${s1}, ${g.b1}u);`,
            `    U2 = PhAotRotr32(Key * ${s2}, ${g.b2}u);`
          );
        } else if (g.hashId === 2) {
          lines.push(`    U1 = Key * ${s1};`, `    U2 = Key * ${s2};`);
        } else if (g.hashId === 3) {
          lines.push(
            `    U1 = PhAotRotr32(Key * ${s1}, ${g.b2}u);`,
            `    U2 = PhAotRotr32(Key * ${s2}, ${g.b3}u);`
          );
        } else if (g.hashId === 4) {
          lines.push(
            `    U1 = PhAotRotr32(Key * ${s1}, ${g.b2}u) * ${s4};`,
            `    U2 = PhAotRotr32(Key * ${s2}, ${g.b3}u) * ${s5};`
          );
        } else if (g.hashId === 5) {
          lines.push(
            `    U1 = (Key ^ (Key >> ${g.b2}u)) * ${s1};`,
            `    U2 = (Key ^ (Key >> ${g.b3}u)) * ${s2};`
          );
        } else {
          lines.push(
            `    P1 = Key * ${s1};`,
            `    P2 = Key * ${s2};`,
            `    U1 = (P1 ^ (P1 >> ${g.b2}u)) * ${s4};`,
            `    U2 = (P2 ^ (P2 >> ${g.b3}u)) * ${s5};`
          );
        }
        lines.push(
          `    V1 = (uint32_t)(((uint64_t)U1 * ${g.bank1}ULL) >> 32u);`,
          `    V2 = ${g.bank1}u + (uint32_t)(((uint64_t)U2 * ${g.bank2}ULL) >> 32u);`
        );
      } else {
        const b2Add = g.isBipartite ? `${g.bank1}u + ` : "";
        if (g.hashId === 6) {
          lines.push("    uint32_t P1;", "    uint32_t P2;");
        }
        lines.push("    uint32_t V1;", "    uint32_t V2;", "");
        if (g.keyBits === 64) {
          lines.push(downsizeStmtC);
        }
        if (g.hashId === 1) {
          lines.push(
            `    V1 = ((Key * ${s1}) >> ${g.b1}u) & ${hMask};`,
            `    V2 = ${b2Add}(((Key * ${s2}) >> ${g.b2}u) & ${hMask});`
          );
        } else if (g.hashId === 2) {
          lines.push(
            `    V1 = (Key * ${s1}) >> ${g.b1}u;`,
            `    V2 = ${b2Add}((Key * ${s2}) >> ${g.b1}u);`
          );
        } else if (g.hashId === 3) {
          lines.push(
            `    V1 = PhAotRotr32(Key * ${s1}, ${g.b2}u) >> ${g.b1}u;`,
            `    V2 = ${b2Add}(PhAotRotr32(Key * ${s2}, ${g.b3}u) >> ${g.b1}u);`
          );
        } else if (g.hashId === 4) {
          lines.push(
            `    V1 = (PhAotRotr32(Key * ${s1}, ${g.b2}u) * ${s4}) >> ${g.b1}u;`,
            `    V2 = ${b2Add}((PhAotRotr32(Key * ${s2}, ${g.b3}u) * ${s5}) >> ${g.b1}u);`
          );
        } else if (g.hashId === 5) {
          lines.push(
            `    V1 = ((Key ^ (Key >> ${g.b2}u)) * ${s1}) >> ${g.b1}u;`,
            `    V2 = ${b2Add}(((Key ^ (Key >> ${g.b3}u)) * ${s2}) >> ${g.b1}u);`
          );
        } else {
          lines.push(
            `    P1 = Key * ${s1};`,
            `    P2 = Key * ${s2};`,
            `    V1 = ((P1 ^ (P1 >> ${g.b2}u)) * ${s4}) >> ${g.b1}u;`,
            `    V2 = ${b2Add}(((P2 ^ (P2 >> ${g.b3}u)) * ${s5}) >> ${g.b1}u);`
          );
        }
      }

      if (g.indexMask === 0xffffffff) {
        lines.push(
          `    return (uint32_t)(${tblName}[V1] +`,
          `                      ${tblName}[V2]);`
        );
      } else {
        lines.push(
          `    return ((uint32_t)${tblName}[V1] +`,
          `            (uint32_t)${tblName}[V2]) & ${iMask};`
        );
      }
      lines.push("}");
      return lines.join("\n");
    }

    function emitWatSimdLegExpr(g, isLeg2) {
      const mulA = hex32Wat(isLeg2 ? g.seeds[1] : g.seeds[0]);
      const mulB = hex32Wat(isLeg2 ? g.seeds[4] : g.seeds[3]);
      const rot = isLeg2 ? g.b3 : g.b2;
      const msrShift = isLeg2 ? g.b2 : g.b1;
      const outVar = isLeg2 ? "$V2Bytes" : "$V1Bytes";
      const bankVar = isLeg2 ? "$Bank2Vec" : "$Bank1Vec";
      const lines = [];

      if (g.hashId === 1) {
        lines.push(
          `        (local.set $TmpVec (i32x4.mul (local.get $KeysVec) (i32x4.splat (i32.const ${mulA}))))`
        );
        if (g.isFastRange) {
          lines.push(
            `        (local.set $TmpVec (v128.or`,
            `          (i32x4.shr_u (local.get $TmpVec) (i32.const ${msrShift}))`,
            `          (i32x4.shl   (local.get $TmpVec) (i32.const ${(32 - msrShift) & 31}))))`
          );
        } else {
          lines.push(
            `        (local.set $TmpVec (v128.and`,
            `          (i32x4.shr_u (local.get $TmpVec) (i32.const ${msrShift}))`,
            `          (i32x4.splat (i32.const ${hex32Wat(g.hashMask)}))))`
          );
        }
      } else if (g.hashId === 2) {
        if (g.isFastRange) {
          lines.push(
            `        (local.set $TmpVec (i32x4.mul (local.get $KeysVec) (i32x4.splat (i32.const ${mulA}))))`
          );
        } else {
          lines.push(
            `        (local.set $TmpVec (i32x4.shr_u`,
            `          (i32x4.mul (local.get $KeysVec) (i32x4.splat (i32.const ${mulA})))`,
            `          (i32.const ${g.b1})))`
          );
        }
      } else if (g.hashId === 3) {
        lines.push(
          `        (local.set $TmpVec (i32x4.mul (local.get $KeysVec) (i32x4.splat (i32.const ${mulA}))))`,
          `        (local.set $TmpVec (v128.or`,
          `          (i32x4.shr_u (local.get $TmpVec) (i32.const ${rot}))`,
          `          (i32x4.shl   (local.get $TmpVec) (i32.const ${(32 - rot) & 31}))))`
        );
        if (!g.isFastRange && g.b1 !== 0) {
          lines.push(
            `        (local.set $TmpVec (i32x4.shr_u (local.get $TmpVec) (i32.const ${g.b1})))`
          );
        }
      } else if (g.hashId === 4) {
        lines.push(
          `        (local.set $TmpVec (i32x4.mul (local.get $KeysVec) (i32x4.splat (i32.const ${mulA}))))`,
          `        (local.set $TmpVec (i32x4.mul`,
          `          (v128.or (i32x4.shr_u (local.get $TmpVec) (i32.const ${rot}))`,
          `                   (i32x4.shl   (local.get $TmpVec) (i32.const ${(32 - rot) & 31})))`,
          `          (i32x4.splat (i32.const ${mulB}))))`
        );
        if (!g.isFastRange && g.b1 !== 0) {
          lines.push(
            `        (local.set $TmpVec (i32x4.shr_u (local.get $TmpVec) (i32.const ${g.b1})))`
          );
        }
      } else if (g.hashId === 5) {
        lines.push(
          `        (local.set $TmpVec (i32x4.mul`,
          `          (v128.xor (local.get $KeysVec) (i32x4.shr_u (local.get $KeysVec) (i32.const ${rot})))`,
          `          (i32x4.splat (i32.const ${mulA}))))`
        );
        if (!g.isFastRange && g.b1 !== 0) {
          lines.push(
            `        (local.set $TmpVec (i32x4.shr_u (local.get $TmpVec) (i32.const ${g.b1})))`
          );
        }
      } else {
        lines.push(
          `        (local.set $TmpVec (i32x4.mul (local.get $KeysVec) (i32x4.splat (i32.const ${mulA}))))`,
          `        (local.set $TmpVec (i32x4.mul`,
          `          (v128.xor (local.get $TmpVec) (i32x4.shr_u (local.get $TmpVec) (i32.const ${rot})))`,
          `          (i32x4.splat (i32.const ${mulB}))))`
        );
        if (!g.isFastRange && g.b1 !== 0) {
          lines.push(
            `        (local.set $TmpVec (i32x4.shr_u (local.get $TmpVec) (i32.const ${g.b1})))`
          );
        }
      }

      if (g.isFastRange) {
        lines.push(
          `        ;; 4-wide FastRange32: i64x2.extmul_{low,high}_i32x4_u + i8x16.shuffle -> ARM64 UMULL/UMULL2 + UZP2`,
          `        (local.set ${outVar} (i32x4.shl`,
          `          (i8x16.shuffle 4 5 6 7 12 13 14 15 20 21 22 23 28 29 30 31`,
          `            (i64x2.extmul_low_i32x4_u  (local.get $TmpVec) (local.get ${bankVar}))`,
          `            (i64x2.extmul_high_i32x4_u (local.get $TmpVec) (local.get ${bankVar})))`,
          `          (i32.const ${g.elemShift})))`
        );
      } else {
        lines.push(
          `        (local.set ${outVar} (i32x4.shl (local.get $TmpVec) (i32.const ${g.elemShift})))`
        );
      }
      return lines.join("\n");
    }

    function emitRawDogSimdWatSample(g) {
      const b1Off = hex32Wat(g.bank1ByteOffset);
      const b2Off = hex32Wat(g.bank2ByteOffset);
      const maskWrapOpen = g.indexMask !== 0xffffffff ? "(i32.and " : "";
      const maskWrapClose =
        g.indexMask !== 0xffffffff
          ? ` (i32.const ${hex32Wat(g.indexMask)}))`
          : "";
      const note64 =
        g.keyBits === 64
          ? ";; Note: 64-bit workloads downsize to u32[] first or use RawDog-WASM Scalar inline bit-run gather.\n"
          : "";

      const bankSetup = g.isFastRange
        ? [
            `    (local.set $Bank1Vec (i32x4.splat (i32.const ${g.bank1})))`,
            `    (local.set $Bank2Vec (i32x4.splat (i32.const ${g.bank2})))`,
          ].join("\n") + "\n"
        : "";

      const laneGathers = [0, 1, 2, 3]
        .map(
          (lane) =>
            `        (local.set $Acc (i32.add (local.get $Acc) ${maskWrapOpen}(i32.add\n` +
            `          (${g.wasmLoadOp} offset=${b1Off} align=${g.wasmLoadAlign} (i32x4.extract_lane ${lane} (local.get $V1Bytes)))\n` +
            `          (${g.wasmLoadOp} offset=${b2Off} align=${g.wasmLoadAlign} (i32x4.extract_lane ${lane} (local.get $V2Bytes))))${maskWrapClose}))`
        )
        .join("\n");

      return (
        `${note64};; Synthesized in memory by rawdog-wasm-jit.mjs (<0.3 ms, ~920 B .wasm module)\n` +
        `;; Hash: ${g.hashName} · Layout: ${g.graphName} (Bank1=${g.bank1}, Bank2=${g.bank2 || g.bank1})\n` +
        `(module\n` +
        `  (import "env" "memory" (memory 1))\n` +
        `  (func (export "benchThroughputSimd128")\n` +
        `    (param $QueriesPtr i32) (param $Count i32) (param $Rounds i32) (result i32)\n` +
        `    (local $Acc i32) (local $Cursor i32) (local $VecEnd i32)\n` +
        `    (local $KeysVec v128) (local $TmpVec v128) (local $V1Bytes v128) (local $V2Bytes v128)\n` +
        `    (local $Bank1Vec v128) (local $Bank2Vec v128)\n` +
        bankSetup +
        `    (local.set $VecEnd (i32.add (local.get $QueriesPtr)\n` +
        `      (i32.shl (i32.and (local.get $Count) (i32.const -4)) (i32.const 2))))\n` +
        `    (local.set $Cursor (local.get $QueriesPtr))\n` +
        `    (block $Break\n` +
        `      (loop $VecLoop\n` +
        `        (br_if $Break (i32.ge_u (local.get $Cursor) (local.get $VecEnd)))\n` +
        `        (local.set $KeysVec (v128.load align=4 (local.get $Cursor)))\n\n` +
        `        ;; Leg 1: 4 keys -> 4 byte-scaled Bank1 offsets\n` +
        emitWatSimdLegExpr(g, false) +
        `\n\n        ;; Leg 2: 4 keys -> 4 byte-scaled Bank2 offsets (base folded into offset=${b2Off})\n` +
        emitWatSimdLegExpr(g, true) +
        `\n\n        ;; 4-lane immediate-offset Assigned[] gather\n` +
        laneGathers +
        `\n        (local.set $Cursor (i32.add (local.get $Cursor) (i32.const 16)))\n` +
        `        (br $VecLoop)))\n` +
        `    (local.get $Acc)))`
      );
    }

    function emitWatScalarRawHash(g, isLeg2) {
      const mulA = hex32Wat(isLeg2 ? g.seeds[1] : g.seeds[0]);
      const mulB = hex32Wat(isLeg2 ? g.seeds[4] : g.seeds[3]);
      const rot = isLeg2 ? g.b3 : g.b2;
      const msrShift = isLeg2 ? g.b2 : g.b1;

      if (g.hashId === 1) {
        if (g.isFastRange) {
          return `(i32.rotr (i32.mul (local.get $Key) (i32.const ${mulA})) (i32.const ${msrShift}))`;
        }
        return `(i32.and (i32.shr_u (i32.mul (local.get $Key) (i32.const ${mulA})) (i32.const ${msrShift})) (i32.const ${hex32Wat(g.hashMask)}))`;
      }
      if (g.hashId === 2) {
        const prod = `(i32.mul (local.get $Key) (i32.const ${mulA}))`;
        return g.isFastRange ? prod : `(i32.shr_u ${prod} (i32.const ${g.b1}))`;
      }
      if (g.hashId === 3) {
        const rotExpr = `(i32.rotr (i32.mul (local.get $Key) (i32.const ${mulA})) (i32.const ${rot}))`;
        return g.isFastRange ? rotExpr : `(i32.shr_u ${rotExpr} (i32.const ${g.b1}))`;
      }
      if (g.hashId === 4) {
        const m4 = `(i32.mul (i32.rotr (i32.mul (local.get $Key) (i32.const ${mulA})) (i32.const ${rot})) (i32.const ${mulB}))`;
        return g.isFastRange ? m4 : `(i32.shr_u ${m4} (i32.const ${g.b1}))`;
      }
      if (g.hashId === 5) {
        const xm = `(i32.mul (i32.xor (local.get $Key) (i32.shr_u (local.get $Key) (i32.const ${rot}))) (i32.const ${mulA}))`;
        return g.isFastRange ? xm : `(i32.shr_u ${xm} (i32.const ${g.b1}))`;
      }
      const mxm = `(i32.mul (i32.xor (local.tee $Scratch (i32.mul (local.get $Key) (i32.const ${mulA}))) (i32.shr_u (local.get $Scratch) (i32.const ${rot}))) (i32.const ${mulB}))`;
      return g.isFastRange ? mxm : `(i32.shr_u ${mxm} (i32.const ${g.b1}))`;
    }

    function emitRawDogScalarWatSample(g) {
      const b1Off = hex32Wat(g.bank1ByteOffset);
      const b2Off = hex32Wat(g.bank2ByteOffset);

      function wrapLegLoad(isLeg2) {
        const raw = emitWatScalarRawHash(g, isLeg2);
        const bank = isLeg2 ? g.bank2 : g.bank1;
        const off = isLeg2 ? b2Off : b1Off;
        if (g.isFastRange) {
          return (
            `      (${g.wasmLoadOp} offset=${off} align=${g.wasmLoadAlign}\n` +
            `        (i32.shl\n` +
            `          (i32.wrap_i64 (i64.shr_u\n` +
            `            (i64.mul (i64.extend_i32_u ${raw}) (i64.const ${bank}))\n` +
            `            (i64.const 32)))\n` +
            `          (i32.const ${g.elemShift})))`
          );
        }
        return (
          `      (${g.wasmLoadOp} offset=${off} align=${g.wasmLoadAlign}\n` +
          `        (i32.shl ${raw} (i32.const ${g.elemShift})))`
        );
      }

      const paramSig =
        g.keyBits === 64 ? "(param $RawKey64 i64)" : "(param $Key i32)";
      let localsLine = "";
      if (g.keyBits === 64) {
        const maskBig = g.downsizeHex ? BigInt(g.downsizeHex) : 0n;
        const bmLabel = g.downsizeHex || "0x00000000ffffffff (low 32 bits)";
        const runs = [];
        let dstBit = 0;
        let bitPos = 0;
        while (bitPos < 64) {
          if (((maskBig >> BigInt(bitPos)) & 1n) === 0n) {
            bitPos++;
            continue;
          }
          const start = bitPos;
          while (bitPos < 64 && ((maskBig >> BigInt(bitPos)) & 1n) === 1n) {
            bitPos++;
          }
          const len = bitPos - start;
          runs.push({ start, len, dstBit });
          dstBit += len;
        }
        let downsizeWat;
        if (maskBig === 0n || maskBig === 0xffffffffn) {
          downsizeWat = "    (local.set $Key (i32.wrap_i64 (local.get $RawKey64)))\n";
        } else if (runs.length <= 12) {
          const terms = runs.map((r) => {
            const runMask = hex32Wat(
              Number(((1n << BigInt(r.len)) - 1n) << BigInt(r.dstBit)) >>> 0
            );
            const delta = r.start - r.dstBit;
            const shifted =
              delta > 0
                ? `(i32.wrap_i64 (i64.shr_u (local.get $RawKey64) (i64.const ${delta})))`
                : delta < 0
                  ? `(i32.shl (i32.wrap_i64 (local.get $RawKey64)) (i32.const ${-delta}))`
                  : `(i32.wrap_i64 (local.get $RawKey64))`;
            return `(i32.and ${shifted} (i32.const ${runMask}))`;
          });
          let accExpr = terms[0];
          for (let ti = 1; ti < terms.length; ti++) {
            accExpr = `(i32.or\n      ${accExpr}\n      ${terms[ti]})`;
          }
          downsizeWat = `    (local.set $Key ${accExpr})\n`;
        } else {
          downsizeWat =
            `    ;; >12 disjoint bit runs: compact LSB-peeling gather loop over ${g.downsizeHex}\n` +
            `    (local.set $Rem64 (i64.const ${g.downsizeHex}))\n` +
            `    (local.set $Bit32 (i32.const 1))\n` +
            `    (block $Done (loop $NextBit\n` +
            `      (br_if $Done (i64.eqz (local.get $Rem64)))\n` +
            `      (if (i64.ne (i64.and (local.get $RawKey64) (i64.and (local.get $Rem64) (i64.sub (i64.const 0) (local.get $Rem64)))) (i64.const 0))\n` +
            `        (then (local.set $Key (i32.or (local.get $Key) (local.get $Bit32)))))\n` +
            `      (local.set $Rem64 (i64.and (local.get $Rem64) (i64.sub (local.get $Rem64) (i64.const 1))))\n` +
            `      (local.set $Bit32 (i32.shl (local.get $Bit32) (i32.const 1)))\n` +
            `      (br $NextBit)))\n`;
        }
        const extraLocals =
          runs.length > 12 ? " (local $Bit32 i32) (local $Rem64 i64)" : "";
        localsLine =
          `    (local $Key i32) (local $Scratch i32)${extraLocals}\n` +
          `    ;; Specialized 64->32 DownsizeBitmap extraction (${bmLabel})\n` +
          downsizeWat;
      } else if (g.hashId === 6) {
        localsLine = "    (local $Scratch i32)\n";
      }

      const sumExpr = `    (i32.add\n${wrapLegLoad(false)}\n${wrapLegLoad(true)})`;
      const finalExpr =
        g.indexMask !== 0xffffffff
          ? `    (i32.and\n${sumExpr.replace(/^ {4}/gm, "      ")}\n      (i32.const ${hex32Wat(g.indexMask)}))`
          : sumExpr;

      return (
        `;; Synthesized in memory by rawdog-wasm-jit.mjs (zero descriptor loads; all seeds & offsets immediate)\n` +
        `;; Hash: ${g.hashName} · Layout: ${g.graphName} · Bank1 offset=${b1Off}, Bank2 offset=${b2Off}\n` +
        `(module\n` +
        `  (import "env" "memory" (memory 1))\n` +
        `  (func (export "lookup") ${paramSig} (result i32)\n` +
        localsLine +
        finalExpr +
        `))`
      );
    }

    function emitGenericChmC11Sample(g) {
      let hashLegSnippet;
      if (g.isFastRange) {
        const hashMap = {
          1: "U1 = PhWasmRotr32(Key * Table->Seed1, Byte1);\n    U2 = PhWasmRotr32(Key * Table->Seed2, Byte2);",
          2: "U1 = Key * Table->Seed1;\n    U2 = Key * Table->Seed2;",
          3: "U1 = PhWasmRotr32(Key * Table->Seed1, Byte2);\n    U2 = PhWasmRotr32(Key * Table->Seed2, Byte3);",
          4: "U1 = PhWasmRotr32(Key * Table->Seed1, Byte2) * Table->Seed4;\n    U2 = PhWasmRotr32(Key * Table->Seed2, Byte3) * Table->Seed5;",
          5: "U1 = (Key ^ (Key >> Byte2)) * Table->Seed1;\n    U2 = (Key ^ (Key >> Byte3)) * Table->Seed2;",
          6: "P1 = Key * Table->Seed1;\n    P2 = Key * Table->Seed2;\n    U1 = (P1 ^ (P1 >> Byte2)) * Table->Seed4;\n    U2 = (P2 ^ (P2 >> Byte3)) * Table->Seed5;",
        };
        hashLegSnippet =
          `    ${hashMap[g.hashId]}\n` +
          `    V1 = (uint32_t)(((uint64_t)U1 * (uint64_t)Table->Bank1Elements) >> 32u);\n` +
          `    V2 = Table->Bank1Elements +\n` +
          `         (uint32_t)(((uint64_t)U2 * (uint64_t)Table->Bank2Elements) >> 32u);`;
      } else {
        const b2Base = g.isBipartite ? "(Table->HashMask + 1u) + " : "";
        const hashMap = {
          1: `V1 = ((Key * Table->Seed1) >> Byte1) & Table->HashMask;\n    V2 = ${b2Base}(((Key * Table->Seed2) >> Byte2) & Table->HashMask);`,
          2: `V1 = (Key * Table->Seed1) >> Byte1;\n    V2 = ${b2Base}((Key * Table->Seed2) >> Byte1);`,
          3: `V1 = PhWasmRotr32(Key * Table->Seed1, Byte2) >> Byte1;\n    V2 = ${b2Base}(PhWasmRotr32(Key * Table->Seed2, Byte3) >> Byte1);`,
          4: `V1 = (PhWasmRotr32(Key * Table->Seed1, Byte2) * Table->Seed4) >> Byte1;\n    V2 = ${b2Base}((PhWasmRotr32(Key * Table->Seed2, Byte3) * Table->Seed5) >> Byte1);`,
          5: `V1 = ((Key ^ (Key >> Byte2)) * Table->Seed1) >> Byte1;\n    V2 = ${b2Base}(((Key ^ (Key >> Byte3)) * Table->Seed2) >> Byte1);`,
          6: `P1 = Key * Table->Seed1;\n    P2 = Key * Table->Seed2;\n    V1 = ((P1 ^ (P1 >> Byte2)) * Table->Seed4) >> Byte1;\n    V2 = ${b2Base}(((P2 ^ (P2 >> Byte3)) * Table->Seed5) >> Byte1);`,
        };
        hashLegSnippet = `    ${hashMap[g.hashId]}`;
      }

      const locals = [];
      if (g.keyBits === 64) locals.push("    uint32_t Key;");
      locals.push("    uint32_t Byte1;", "    uint32_t Byte2;");
      if (g.hashId >= 3) locals.push("    uint32_t Byte3;");
      if (g.hashId === 6) locals.push("    uint32_t P1;", "    uint32_t P2;");
      if (g.isFastRange) locals.push("    uint32_t U1;", "    uint32_t U2;");
      locals.push("    uint32_t V1;", "    uint32_t V2;");
      locals.push(`    const ${g.elemTypeC} *Assigned;`);

      return [
        `// Freestanding C11 oracle in PerfectHashWasmCore.c (perfecthash-core.wasm, 41.6 KiB)`,
        `// Reads seeds, masks, and bank geometry dynamically from PH_WASM_TABLE_DESCRIPTOR.`,
        "PH_WASM_INLINE",
        "uint32_t",
        g.keyBits === 64 ? "PhWasmChm01Lookup64Inline(" : "PhWasmChm01LookupInline(",
        "    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,",
        "    _In_ const void *TableData,",
        g.keyBits === 64 ? "    _In_ uint64_t RawKey" : "    _In_ uint32_t Key",
        "    )",
        "{",
        ...locals,
        "",
        ...(g.keyBits === 64
          ? [
              "    Key = (Table->DownsizeBitmap != 0ULL)",
              "        ? PhWasmExtractBits64(RawKey, Table->DownsizeBitmap)",
              "        : (uint32_t)RawKey;",
            ]
          : []),
        "    Byte1 = Table->Seed3 & 0x1Fu;",
        "    Byte2 = (Table->Seed3 >> 8u) & 0x1Fu;",
        ...(g.hashId >= 3 ? ["    Byte3 = (Table->Seed3 >> 16u) & 0x1Fu;"] : []),
        hashLegSnippet,
        "",
        `    Assigned = (const ${g.elemTypeC} *)TableData;`,
        "    return ((uint32_t)Assigned[V1] + (uint32_t)Assigned[V2]) & Table->IndexMask;",
        "}",
      ].join("\n");
    }

    function emitCompactPilotC11Sample() {
      const dsInfo = resolveActiveDatasetInfo();
      const liveRep = getMatchingLiveReport(dsInfo);
      const liveP = liveRep?.compactPilotTable;
      const n = liveP ? liveP.numberOfKeys : dsInfo.numberOfKeys;
      const keyBits = liveRep?.dataset?.keyBits || dsInfo.keyBits;
      const numParts = liveP ? liveP.numParts : Math.max(1, Math.ceil(n / 98304));
      const bucketsPerPart = liveP
        ? liveP.bucketsPerPart
        : Math.max(16, Math.ceil(n / numParts / 4.2));
      const slotsPerPart = liveP
        ? liveP.slotsPerPart
        : Math.ceil((n / numParts) * 1.012);
      const remapCount = liveP
        ? liveP.remapCount
        : Math.max(16, slotsPerPart * numParts - n);
      const bpk = liveP ? liveP.bitsPerKey.toFixed(2) : "2.58";

      return [
        `// CompactPilot (PilotMphf) ~${bpk} bits/key minimal perfect hash lookup`,
        `// Geometry for N=${n.toLocaleString()} (${keyBits}-bit keys): Parts=${numParts}, Buckets/Part=${bucketsPerPart}, Slots/Part=${slotsPerPart}, Remap=${remapCount}`,
        "PH_WASM_INLINE",
        "uint32_t",
        "PhWasmCompactPilotLookupInline(",
        "    _In_ const PH_WASM_TABLE_DESCRIPTOR *Table,",
        "    _In_ const uint8_t *Pilots,",
        "    _In_ const uint32_t *Remap,",
        "    _In_ uint64_t RawKey",
        "    )",
        "{",
        "    uint64_t Hx;",
        "    uint32_t Part;",
        "    uint32_t Bucket;",
        "    uint32_t GlobalBucket;",
        "    uint8_t Pilot;",
        "    uint32_t Relative;",
        "    uint32_t Slot;",
        "",
        "    Hx = PhWasmSplitMix64(RawKey ^ Table->GlobalSeed);",
        "    Bucket = PhWasmPilotExtractPartAndBucket(",
        "        Hx,",
        "        Table->NumParts,",
        "        Table->BucketsPerPart,",
        "        &Part",
        "    );",
        "    GlobalBucket = Part * Table->BucketsPerPart + Bucket;",
        "    Pilot = Pilots[GlobalBucket];",
        "    Relative = PhWasmPilotHashSlotWithCoeff(",
        "        Hx,",
        "        PhWasmPilotCoeffTable[Pilot],",
        "        Table->SlotsPerPart",
        "    );",
        "    Slot = Part * Table->SlotsPerPart + Relative;",
        "    if (PH_WASM_LIKELY(Slot < Table->NumberOfKeys)) {",
        "        return Slot;",
        "    }",
        "    return Remap[Slot - Table->NumberOfKeys];",
        "}",
      ].join("\n");
    }

    function emitFlatHashC11Sample() {
      const dsInfo = resolveActiveDatasetInfo();
      const liveRep = getMatchingLiveReport(dsInfo);
      const n = liveRep?.dataset?.numberOfKeys || dsInfo.numberOfKeys;
      const keyBits = liveRep?.dataset?.keyBits || dsInfo.keyBits;
      const cap = roundUpPow2U32(Math.max(16, n * 2));
      const keyType = keyBits === 64 ? "uint64_t" : "uint32_t";
      const fibFn = keyBits === 64 ? "PhWasmFibHash64" : "PhWasmFibHash32";
      const fnName = keyBits === 64 ? "PhWasmFlatHashLookup64" : "PhWasmFlatHashLookup32";

      return [
        `// Fair in-WASM baseline: power-of-two <=50%-load linear-probing flat hash table`,
        `// Capacity=${cap.toLocaleString()} slots for N=${n.toLocaleString()} (${((cap * (keyBits / 8 + 5) * 8) / n).toFixed(1)} bits/key)`,
        "PH_WASM_INLINE",
        "uint32_t",
        `${fnName}(`,
        `    _In_reads_(Capacity) const ${keyType} *SlotsKey,`,
        "    _In_reads_(Capacity) const uint32_t *SlotsValue,",
        "    _In_reads_(Capacity) const uint8_t *Occupied,",
        "    _In_ uint32_t Mask,",
        "    _In_ uint32_t Shift,",
        `    _In_ ${keyType} Key`,
        "    )",
        "{",
        "    uint32_t Slot;",
        "",
        `    Slot = ${fibFn}(Key, Shift) & Mask;`,
        "    while (Occupied[Slot]) {",
        "        if (PH_WASM_LIKELY(SlotsKey[Slot] == Key)) {",
        "            return SlotsValue[Slot];",
        "        }",
        "        Slot = (Slot + 1u) & Mask;",
        "    }",
        "    return 0xFFFFFFFFu;",
        "}",
      ].join("\n");
    }

    function emitBinarySearchC11Sample() {
      const dsInfo = resolveActiveDatasetInfo();
      const liveRep = getMatchingLiveReport(dsInfo);
      const n = liveRep?.dataset?.numberOfKeys || dsInfo.numberOfKeys;
      const keyBits = liveRep?.dataset?.keyBits || dsInfo.keyBits;
      const keyType = keyBits === 64 ? "uint64_t" : "uint32_t";
      const fnName = keyBits === 64 ? "PhWasmLowerBound64" : "PhWasmLowerBound32";
      const steps = Math.ceil(Math.log2(Math.max(2, n)));

      return [
        `// Fair in-WASM baseline: branchless sorted lower-bound search (~${steps} select steps for N=${n.toLocaleString()})`,
        `// Ternary lowers to WebAssembly 'select', avoiding branch-misprediction stalls.`,
        "PH_WASM_INLINE",
        "uint32_t",
        `${fnName}(`,
        `    _In_reads_(NumberOfKeys) const ${keyType} *SortedKeys,`,
        "    _In_ uint32_t NumberOfKeys,",
        `    _In_ ${keyType} Target`,
        "    )",
        "{",
        "    uint32_t Base;",
        "    uint32_t Length;",
        "    uint32_t Half;",
        "",
        "    Base = 0u;",
        "    Length = NumberOfKeys;",
        "    while (Length > 1u) {",
        "        Half = Length >> 1u;",
        "        Base += (SortedKeys[Base + Half - 1u] < Target) ? Half : 0u;",
        "        Length -= Half;",
        "    }",
        "    return Base;",
        "}",
      ].join("\n");
    }

    function emitJsMapSample() {
      const dsInfo = resolveActiveDatasetInfo();
      const liveRep = getMatchingLiveReport(dsInfo);
      const keyBits = liveRep?.dataset?.keyBits || dsInfo.keyBits;
      const arrType = keyBits === 64 ? "BigInt[]" : "Uint32Array";

      return [
        `// Browser JS engine baseline (${envInfo.browserEngine}) — ~288+ bits/key estimated heap`,
        `// Pre-populated with N keys -> [0..N); 64-bit BigInts are pre-unboxed outside timed loops.`,
        `function benchJsMapThroughput(jsMap, queries /* ${arrType} */, rounds) {`,
        "  let acc = 0;",
        "  const len = queries.length;",
        "  for (let r = 0; r < rounds; r++) {",
        "    for (let i = 0; i < len; i++) {",
        "      acc = (acc + (jsMap.get(queries[i]) | 0)) | 0;",
        "    }",
        "    acc ^= r;",
        "  }",
        "  return acc >>> 0;",
        "}",
        "",
        "function benchJsMapLatency(jsMap, queries, queryMask, steps) {",
        "  let state = 0;",
        "  for (let s = 0; s < steps; s++) {",
        "    const key = queries[(state + s) & queryMask];",
        "    state = ((jsMap.get(key) | 0) ^ (state >>> 3)) >>> 0;",
        "  }",
        "  return state >>> 0;",
        "}",
      ].join("\n");
    }

    let previewWasmMem = null;
    const rawdogByteCache = new Map();

    function synthesizeLiveRawDogBytes(g, enableSimd) {
      const keyBytes = enableSimd ? 4 : g.keyBits / 8;
      const cacheKey = [
        g.hashId,
        g.flags,
        g.assignedBytes,
        keyBytes,
        g.downsizeHex || "0",
        g.seeds.join(","),
        g.hashMask,
        g.indexMask,
        g.bank1,
        g.bank2,
        enableSimd ? 1 : 0,
      ].join("|");
      if (rawdogByteCache.has(cacheKey)) {
        return rawdogByteCache.get(cacheKey);
      }
      try {
        if (!previewWasmMem) {
          previewWasmMem = new WebAssembly.Memory({ initial: 1 });
        }
        const desc = {
          algorithmId: 1,
          hashFunctionId: g.hashId,
          flags:
            (g.flags |
              (g.assignedBytes === 2 ? 4 : 0) |
              (keyBytes === 8 ? 32 : 0)) >>>
            0,
          originalKeySizeInBytes: keyBytes,
          assignedElementSizeInBytes: g.assignedBytes,
          downsizeBitmap: g.downsizeHex ? BigInt(g.downsizeHex) : 0n,
          seed1: g.seeds[0] >>> 0,
          seed2: g.seeds[1] >>> 0,
          seed3: g.seeds[2] >>> 0,
          seed4: g.seeds[3] >>> 0,
          seed5: g.seeds[4] >>> 0,
          hashMask: g.hashMask >>> 0,
          indexMask: g.indexMask >>> 0,
          bank1Elements: g.bank1 >>> 0,
          bank2Elements: g.bank2 >>> 0,
          tableDataByteOffset: g.bank1ByteOffset >>> 0,
        };
        const res = compileRawDogWasmJit(desc, previewWasmMem, {
          enableSimd: Boolean(enableSimd),
        });
        const entry = {
          bytes: res.bytes,
          byteLength: res.byteLength,
          simdCompiled: res.simdCompiled,
        };
        if (rawdogByteCache.size >= 128) {
          rawdogByteCache.clear();
        }
        rawdogByteCache.set(cacheKey, entry);
        return entry;
      } catch {
        return null;
      }
    }

    function decomposeDownsizeRuns(downsizeHex) {
      const maskBig = downsizeHex ? BigInt(downsizeHex) : 0n;
      const runs = [];
      let dstBit = 0;
      let bitPos = 0;
      while (bitPos < 64) {
        if (((maskBig >> BigInt(bitPos)) & 1n) === 0n) {
          bitPos++;
          continue;
        }
        const start = bitPos;
        while (bitPos < 64 && ((maskBig >> BigInt(bitPos)) & 1n) === 1n) {
          bitPos++;
        }
        runs.push({ start, len: bitPos - start, dstBit });
        dstBit += bitPos - start;
      }
      return { maskBig, runs };
    }

    function emitRawDogSimdCEquivSample(g) {
      const s1 = hex32C(g.seeds[0]);
      const s2 = hex32C(g.seeds[1]);
      const s4 = hex32C(g.seeds[3]);
      const s5 = hex32C(g.seeds[4]);
      const hMask = hex32C(g.hashMask);
      const iMask = hex32C(g.indexMask);
      const b1Off = hex32C(g.bank1ByteOffset);
      const b2Off = hex32C(g.bank2ByteOffset);
      const synth = synthesizeLiveRawDogBytes(g, true);
      const sizeTag = synth ? `${synth.byteLength} B` : "~920 B";

      function simdLegC(isLeg2) {
        const mulA = isLeg2 ? s2 : s1;
        const mulB = isLeg2 ? s5 : s4;
        const rot = isLeg2 ? g.b3 : g.b2;
        const msrShift = isLeg2 ? g.b2 : g.b1;
        const outVar = isLeg2 ? "V2Bytes" : "V1Bytes";
        const bankVar = isLeg2 ? "Bank2Vec" : "Bank1Vec";
        const out = [];

        if (g.hashId === 1) {
          out.push(
            `        TmpVec = wasm_i32x4_mul(KeysVec, wasm_i32x4_splat(${mulA}));`
          );
          if (g.isFastRange) {
            out.push(
              `        TmpVec = wasm_v128_or(wasm_u32x4_shr(TmpVec, ${msrShift}u),`,
              `                              wasm_i32x4_shl(TmpVec, ${(32 - msrShift) & 31}u));`
            );
          } else {
            out.push(
              `        TmpVec = wasm_v128_and(wasm_u32x4_shr(TmpVec, ${msrShift}u),`,
              `                               wasm_i32x4_splat(${hMask}));`
            );
          }
        } else if (g.hashId === 2) {
          out.push(
            `        TmpVec = wasm_i32x4_mul(KeysVec, wasm_i32x4_splat(${mulA}));`
          );
          if (!g.isFastRange && g.b1 !== 0) {
            out.push(`        TmpVec = wasm_u32x4_shr(TmpVec, ${g.b1}u);`);
          }
        } else if (g.hashId === 3) {
          out.push(
            `        TmpVec = wasm_i32x4_mul(KeysVec, wasm_i32x4_splat(${mulA}));`,
            `        TmpVec = wasm_v128_or(wasm_u32x4_shr(TmpVec, ${rot}u),`,
            `                              wasm_i32x4_shl(TmpVec, ${(32 - rot) & 31}u));`
          );
          if (!g.isFastRange && g.b1 !== 0) {
            out.push(`        TmpVec = wasm_u32x4_shr(TmpVec, ${g.b1}u);`);
          }
        } else if (g.hashId === 4) {
          out.push(
            `        TmpVec = wasm_i32x4_mul(KeysVec, wasm_i32x4_splat(${mulA}));`,
            `        TmpVec = wasm_v128_or(wasm_u32x4_shr(TmpVec, ${rot}u),`,
            `                              wasm_i32x4_shl(TmpVec, ${(32 - rot) & 31}u));`,
            `        TmpVec = wasm_i32x4_mul(TmpVec, wasm_i32x4_splat(${mulB}));`
          );
          if (!g.isFastRange && g.b1 !== 0) {
            out.push(`        TmpVec = wasm_u32x4_shr(TmpVec, ${g.b1}u);`);
          }
        } else if (g.hashId === 5) {
          out.push(
            `        TmpVec = wasm_v128_xor(KeysVec, wasm_u32x4_shr(KeysVec, ${rot}u));`,
            `        TmpVec = wasm_i32x4_mul(TmpVec, wasm_i32x4_splat(${mulA}));`
          );
          if (!g.isFastRange && g.b1 !== 0) {
            out.push(`        TmpVec = wasm_u32x4_shr(TmpVec, ${g.b1}u);`);
          }
        } else {
          out.push(
            `        TmpVec = wasm_i32x4_mul(KeysVec, wasm_i32x4_splat(${mulA}));`,
            `        TmpVec = wasm_v128_xor(TmpVec, wasm_u32x4_shr(TmpVec, ${rot}u));`,
            `        TmpVec = wasm_i32x4_mul(TmpVec, wasm_i32x4_splat(${mulB}));`
          );
          if (!g.isFastRange && g.b1 !== 0) {
            out.push(`        TmpVec = wasm_u32x4_shr(TmpVec, ${g.b1}u);`);
          }
        }

        if (g.isFastRange) {
          out.push(
            `        // Lowers to ARM64 NEON UMULL + UMULL2 + UZP2 (4x FastRange32 high-halves)`,
            `        ${outVar} = wasm_i8x16_shuffle(`,
            `            wasm_u64x2_extmul_low_u32x4(TmpVec, ${bankVar}),`,
            `            wasm_u64x2_extmul_high_u32x4(TmpVec, ${bankVar}),`,
            `            4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31);`,
            `        ${outVar} = wasm_i32x4_shl(${outVar}, ${g.elemShift}u);`
          );
        } else {
          out.push(`        ${outVar} = wasm_i32x4_shl(TmpVec, ${g.elemShift}u);`);
        }
        return out.join("\n");
      }

      const maskSuffix = g.indexMask !== 0xffffffff ? ` & ${iMask}` : "";
      const laneLoads = [0, 1, 2, 3]
        .map(
          (lane) =>
            `        Acc += ((uint32_t)*(const ${g.elemTypeC} *)(WasmMem + ${b1Off} + (uint32_t)wasm_i32x4_extract_lane(V1Bytes, ${lane})) +\n` +
            `                (uint32_t)*(const ${g.elemTypeC} *)(WasmMem + ${b2Off} + (uint32_t)wasm_i32x4_extract_lane(V2Bytes, ${lane})))${maskSuffix};`
        )
        .join("\n");

      return [
        ...(g.keyBits === 64
          ? [
              "// Note: 64-bit workloads downsize to u32[] first or use RawDog Scalar inline bit-run gather.",
            ]
          : []),
        `// Readable C11 + <wasm_simd128.h> equivalent of the ${sizeTag} .wasm binary`,
        `// synthesized at runtime by rawdog-wasm-jit.mjs (${g.hashName} · ${g.graphName}).`,
        "#include <stdint.h>",
        "#include <wasm_simd128.h>",
        "",
        "uint32_t",
        `RawDogSimd128Throughput_${g.hashName}_${g.graphName}(`,
        "    _In_ const uint8_t *WasmMem,",
        "    _In_reads_(Count) const uint32_t *Queries,",
        "    _In_ uint32_t Count",
        "    )",
        "{",
        "    uint32_t Acc;",
        "    uint32_t Index;",
        "    uint32_t VecCount;",
        "    v128_t KeysVec;",
        "    v128_t TmpVec;",
        "    v128_t V1Bytes;",
        "    v128_t V2Bytes;",
        ...(g.isFastRange
          ? ["    v128_t Bank1Vec;", "    v128_t Bank2Vec;"]
          : []),
        "",
        "    Acc = 0u;",
        "    VecCount = Count & ~3u;",
        ...(g.isFastRange
          ? [
              `    Bank1Vec = wasm_i32x4_splat(${g.bank1}u);`,
              `    Bank2Vec = wasm_i32x4_splat(${g.bank2}u);`,
            ]
          : []),
        "    for (Index = 0u; Index < VecCount; Index += 4u) {",
        "        KeysVec = wasm_v128_load(&Queries[Index]);",
        "",
        "        // Leg 1: 4 keys -> 4 byte-scaled Bank1 offsets",
        simdLegC(false),
        "",
        `        // Leg 2: 4 keys -> 4 byte-scaled Bank2 offsets (base baked into ${b2Off})`,
        simdLegC(true),
        "",
        "        // 4-lane immediate-offset gather from linear memory",
        laneLoads,
        "    }",
        "    return Acc;",
        "}",
      ].join("\n");
    }

    function emitRawDogScalarCEquivSample(g) {
      const s1 = hex32C(g.seeds[0]);
      const s2 = hex32C(g.seeds[1]);
      const s4 = hex32C(g.seeds[3]);
      const s5 = hex32C(g.seeds[4]);
      const hMask = hex32C(g.hashMask);
      const iMask = hex32C(g.indexMask);
      const b1Off = hex32C(g.bank1ByteOffset);
      const b2Off = hex32C(g.bank2ByteOffset);
      const synth = synthesizeLiveRawDogBytes(g, false);
      const sizeTag = synth ? `${synth.byteLength} B` : "~560 B";

      const lines = [
        `// Readable C11 equivalent of the ${sizeTag} .wasm scalar module synthesized in memory`,
        `// by rawdog-wasm-jit.mjs — zero struct loads; all seeds & base addresses are immediates.`,
        "#include <stdint.h>",
        "",
      ];

      const needRotr =
        g.hashId === 1 ? g.isFastRange : g.hashId === 3 || g.hashId === 4;
      if (needRotr) {
        lines.push(
          "static inline",
          "uint32_t",
          "Rotr32(",
          "    _In_ uint32_t Value,",
          "    _In_ uint32_t Shift",
          "    )",
          "{",
          "    return (Value >> Shift) | (Value << (32u - Shift));",
          "}",
          ""
        );
      }

      lines.push(
        "uint32_t",
        `RawDogScalarLookup_${g.hashName}_${g.graphName}(`,
        "    _In_ const uint8_t *WasmMem,",
        g.keyBits === 64 ? "    _In_ uint64_t RawKey64" : "    _In_ uint32_t Key",
        "    )",
        "{"
      );

      if (g.keyBits === 64) {
        const { maskBig, runs } = decomposeDownsizeRuns(g.downsizeHex);
        lines.push("    uint32_t Key;");
        if (runs.length > 12) {
          lines.push("    uint32_t Bit32;", "    uint64_t Rem64;", "    uint64_t Lsb64;");
        }
        if (g.hashId === 6) lines.push("    uint32_t P1;", "    uint32_t P2;");
        if (g.isFastRange) lines.push("    uint32_t U1;", "    uint32_t U2;");
        lines.push("    uint32_t ByteOff1;", "    uint32_t ByteOff2;", "    uint32_t Low;", "    uint32_t High;", "");

        if (maskBig === 0n || maskBig === 0xffffffffn) {
          lines.push("    Key = (uint32_t)RawKey64;");
        } else if (runs.length <= 12) {
          const runExprs = runs.map((r) => {
            const rMask = hex32C(
              Number(((1n << BigInt(r.len)) - 1n) << BigInt(r.dstBit)) >>> 0
            );
            const delta = r.start - r.dstBit;
            const shifted =
              delta > 0
                ? `(uint32_t)(RawKey64 >> ${delta}u)`
                : delta < 0
                  ? `((uint32_t)RawKey64 << ${-delta}u)`
                  : "(uint32_t)RawKey64";
            return `(${shifted} & ${rMask})`;
          });
          lines.push(
            `    // Straight-line branchless bit-run gather (${g.downsizeHex}ULL)`,
            `    Key = ${runExprs.join("\n        | ")};`
          );
        } else {
          lines.push(
            `    Key = 0u;`,
            `    Bit32 = 1u;`,
            `    Rem64 = ${g.downsizeHex.toUpperCase()}ULL;`,
            `    while (Rem64 != 0ULL) {`,
            `        Lsb64 = Rem64 & (0ULL - Rem64);`,
            `        if ((RawKey64 & Lsb64) != 0ULL) {`,
            `            Key |= Bit32;`,
            `        }`,
            `        Rem64 &= (Rem64 - 1ULL);`,
            `        Bit32 <<= 1u;`,
            `    }`
          );
        }
      } else {
        if (g.hashId === 6) lines.push("    uint32_t P1;", "    uint32_t P2;");
        if (g.isFastRange) lines.push("    uint32_t U1;", "    uint32_t U2;");
        lines.push("    uint32_t ByteOff1;", "    uint32_t ByteOff2;", "    uint32_t Low;", "    uint32_t High;", "");
      }

      if (g.isFastRange) {
        if (g.hashId === 1) {
          lines.push(`    U1 = Rotr32(Key * ${s1}, ${g.b1}u);`, `    U2 = Rotr32(Key * ${s2}, ${g.b2}u);`);
        } else if (g.hashId === 2) {
          lines.push(`    U1 = Key * ${s1};`, `    U2 = Key * ${s2};`);
        } else if (g.hashId === 3) {
          lines.push(`    U1 = Rotr32(Key * ${s1}, ${g.b2}u);`, `    U2 = Rotr32(Key * ${s2}, ${g.b3}u);`);
        } else if (g.hashId === 4) {
          lines.push(`    U1 = Rotr32(Key * ${s1}, ${g.b2}u) * ${s4};`, `    U2 = Rotr32(Key * ${s2}, ${g.b3}u) * ${s5};`);
        } else if (g.hashId === 5) {
          lines.push(`    U1 = (Key ^ (Key >> ${g.b2}u)) * ${s1};`, `    U2 = (Key ^ (Key >> ${g.b3}u)) * ${s2};`);
        } else {
          lines.push(
            `    P1 = Key * ${s1};`,
            `    P2 = Key * ${s2};`,
            `    U1 = (P1 ^ (P1 >> ${g.b2}u)) * ${s4};`,
            `    U2 = (P2 ^ (P2 >> ${g.b3}u)) * ${s5};`
          );
        }
        lines.push(
          `    ByteOff1 = ((uint32_t)(((uint64_t)U1 * ${g.bank1}ULL) >> 32u)) << ${g.elemShift}u;`,
          `    ByteOff2 = ((uint32_t)(((uint64_t)U2 * ${g.bank2}ULL) >> 32u)) << ${g.elemShift}u;`
        );
      } else {
        if (g.hashId === 1) {
          lines.push(
            `    ByteOff1 = (((Key * ${s1}) >> ${g.b1}u) & ${hMask}) << ${g.elemShift}u;`,
            `    ByteOff2 = (((Key * ${s2}) >> ${g.b2}u) & ${hMask}) << ${g.elemShift}u;`
          );
        } else if (g.hashId === 2) {
          lines.push(
            `    ByteOff1 = ((Key * ${s1}) >> ${g.b1}u) << ${g.elemShift}u;`,
            `    ByteOff2 = ((Key * ${s2}) >> ${g.b1}u) << ${g.elemShift}u;`
          );
        } else if (g.hashId === 3) {
          lines.push(
            `    ByteOff1 = (Rotr32(Key * ${s1}, ${g.b2}u) >> ${g.b1}u) << ${g.elemShift}u;`,
            `    ByteOff2 = (Rotr32(Key * ${s2}, ${g.b3}u) >> ${g.b1}u) << ${g.elemShift}u;`
          );
        } else if (g.hashId === 4) {
          lines.push(
            `    ByteOff1 = ((Rotr32(Key * ${s1}, ${g.b2}u) * ${s4}) >> ${g.b1}u) << ${g.elemShift}u;`,
            `    ByteOff2 = ((Rotr32(Key * ${s2}, ${g.b3}u) * ${s5}) >> ${g.b1}u) << ${g.elemShift}u;`
          );
        } else if (g.hashId === 5) {
          lines.push(
            `    ByteOff1 = (((Key ^ (Key >> ${g.b2}u)) * ${s1}) >> ${g.b1}u) << ${g.elemShift}u;`,
            `    ByteOff2 = (((Key ^ (Key >> ${g.b3}u)) * ${s2}) >> ${g.b1}u) << ${g.elemShift}u;`
          );
        } else {
          lines.push(
            `    P1 = Key * ${s1};`,
            `    P2 = Key * ${s2};`,
            `    ByteOff1 = (((P1 ^ (P1 >> ${g.b2}u)) * ${s4}) >> ${g.b1}u) << ${g.elemShift}u;`,
            `    ByteOff2 = (((P2 ^ (P2 >> ${g.b3}u)) * ${s5}) >> ${g.b1}u) << ${g.elemShift}u;`
          );
        }
      }

      lines.push(
        "",
        `    // Bank1 & Bank2 base addresses are baked directly into WASM ${g.wasmLoadOp} immediates`,
        `    Low  = *(const ${g.elemTypeC} *)(WasmMem + ${b1Off} + ByteOff1);`,
        `    High = *(const ${g.elemTypeC} *)(WasmMem + ${b2Off} + ByteOff2);`,
        g.indexMask === 0xffffffff
          ? "    return Low + High;"
          : `    return (Low + High) & ${iMask};`,
        "}"
      );
      return lines.join("\n");
    }

    function emitRawDogScalarFlatWatSample(g) {
      const b1Off = hex32Wat(g.bank1ByteOffset);
      const b2Off = hex32Wat(g.bank2ByteOffset);

      function flatLegOps(isLeg2) {
        const mulA = hex32Wat(isLeg2 ? g.seeds[1] : g.seeds[0]);
        const mulB = hex32Wat(isLeg2 ? g.seeds[4] : g.seeds[3]);
        const rot = isLeg2 ? g.b3 : g.b2;
        const msrShift = isLeg2 ? g.b2 : g.b1;
        const bank = isLeg2 ? g.bank2 : g.bank1;
        const off = isLeg2 ? b2Off : b1Off;
        const ops = [];

        if (g.hashId === 1) {
          ops.push("    local.get $Key", `    i32.const ${mulA}`, "    i32.mul");
          if (g.isFastRange) {
            ops.push(`    i32.const ${msrShift}`, "    i32.rotr");
          } else {
            ops.push(`    i32.const ${msrShift}`, "    i32.shr_u", `    i32.const ${hex32Wat(g.hashMask)}`, "    i32.and");
          }
        } else if (g.hashId === 2) {
          ops.push("    local.get $Key", `    i32.const ${mulA}`, "    i32.mul");
          if (!g.isFastRange && g.b1 !== 0) ops.push(`    i32.const ${g.b1}`, "    i32.shr_u");
        } else if (g.hashId === 3) {
          ops.push("    local.get $Key", `    i32.const ${mulA}`, "    i32.mul", `    i32.const ${rot}`, "    i32.rotr");
          if (!g.isFastRange && g.b1 !== 0) ops.push(`    i32.const ${g.b1}`, "    i32.shr_u");
        } else if (g.hashId === 4) {
          ops.push(
            "    local.get $Key",
            `    i32.const ${mulA}`,
            "    i32.mul",
            `    i32.const ${rot}`,
            "    i32.rotr",
            `    i32.const ${mulB}`,
            "    i32.mul"
          );
          if (!g.isFastRange && g.b1 !== 0) ops.push(`    i32.const ${g.b1}`, "    i32.shr_u");
        } else if (g.hashId === 5) {
          ops.push(
            "    local.get $Key",
            "    local.get $Key",
            `    i32.const ${rot}`,
            "    i32.shr_u",
            "    i32.xor",
            `    i32.const ${mulA}`,
            "    i32.mul"
          );
          if (!g.isFastRange && g.b1 !== 0) ops.push(`    i32.const ${g.b1}`, "    i32.shr_u");
        } else {
          ops.push(
            "    local.get $Key",
            `    i32.const ${mulA}`,
            "    i32.mul",
            "    local.tee $Scratch",
            "    local.get $Scratch",
            `    i32.const ${rot}`,
            "    i32.shr_u",
            "    i32.xor",
            `    i32.const ${mulB}`,
            "    i32.mul"
          );
          if (!g.isFastRange && g.b1 !== 0) ops.push(`    i32.const ${g.b1}`, "    i32.shr_u");
        }

        if (g.isFastRange) {
          ops.push(
            "    i64.extend_i32_u",
            `    i64.const ${bank}`,
            "    i64.mul",
            "    i64.const 32",
            "    i64.shr_u",
            "    i32.wrap_i64"
          );
        }
        ops.push(
          `    i32.const ${g.elemShift}`,
          "    i32.shl",
          `    ${g.wasmLoadOp} offset=${off} align=${g.wasmLoadAlign}`
        );
        return ops.join("\n");
      }

      const lines = [
        `;; Linear WebAssembly stack instructions (no S-expression parentheses)`,
        `;; Export: lookup(${g.keyBits === 64 ? "$RawKey64: i64" : "$Key: i32"}) -> i32`,
      ];
      if (g.keyBits === 64) {
        const bmLabel = g.downsizeHex || "0x00000000ffffffff";
        lines.push(
          `    ;; Downsize 64-bit $RawKey64 -> 32-bit $Key (${bmLabel})`,
          "    local.get $RawKey64",
          "    ;; ... specialized bit-run shifts & masks ...",
          "    local.set $Key",
          ""
        );
      }
      lines.push(
        `    ;; Leg 1 -> pushes Assigned[V1] onto operand stack`,
        flatLegOps(false),
        "",
        `    ;; Leg 2 -> pushes Assigned[V2] onto operand stack (Bank2 base baked into offset=${b2Off})`,
        flatLegOps(true),
        "",
        "    ;; Combine Assigned[V1] + Assigned[V2]",
        "    i32.add"
      );
      if (g.indexMask !== 0xffffffff) {
        lines.push(`    i32.const ${hex32Wat(g.indexMask)}`, "    i32.and");
      }
      lines.push("    return");
      return lines.join("\n");
    }

    function emitRawDogSimdFlatWatSample(g) {
      const b1Off = hex32Wat(g.bank1ByteOffset);
      const b2Off = hex32Wat(g.bank2ByteOffset);

      function flatSimdLeg(isLeg2) {
        const mulA = hex32Wat(isLeg2 ? g.seeds[1] : g.seeds[0]);
        const mulB = hex32Wat(isLeg2 ? g.seeds[4] : g.seeds[3]);
        const rot = isLeg2 ? g.b3 : g.b2;
        const msrShift = isLeg2 ? g.b2 : g.b1;
        const outVar = isLeg2 ? "$V2Bytes" : "$V1Bytes";
        const bankVar = isLeg2 ? "$Bank2Vec" : "$Bank1Vec";
        const ops = [];

        if (g.hashId === 1) {
          ops.push("    local.get $KeysVec", `    i32.const ${mulA}`, "    i32x4.splat", "    i32x4.mul");
          if (g.isFastRange) {
            ops.push(
              "    local.set $TmpVec",
              "    local.get $TmpVec",
              `    i32.const ${msrShift}`,
              "    i32x4.shr_u",
              "    local.get $TmpVec",
              `    i32.const ${(32 - msrShift) & 31}`,
              "    i32x4.shl",
              "    v128.or"
            );
          } else {
            ops.push(`    i32.const ${msrShift}`, "    i32x4.shr_u", `    i32.const ${hex32Wat(g.hashMask)}`, "    i32x4.splat", "    v128.and");
          }
        } else if (g.hashId === 2) {
          ops.push("    local.get $KeysVec", `    i32.const ${mulA}`, "    i32x4.splat", "    i32x4.mul");
          if (!g.isFastRange && g.b1 !== 0) ops.push(`    i32.const ${g.b1}`, "    i32x4.shr_u");
        } else if (g.hashId === 3) {
          ops.push(
            "    local.get $KeysVec",
            `    i32.const ${mulA}`,
            "    i32x4.splat",
            "    i32x4.mul",
            "    local.set $TmpVec",
            "    local.get $TmpVec",
            `    i32.const ${rot}`,
            "    i32x4.shr_u",
            "    local.get $TmpVec",
            `    i32.const ${(32 - rot) & 31}`,
            "    i32x4.shl",
            "    v128.or"
          );
          if (!g.isFastRange && g.b1 !== 0) ops.push(`    i32.const ${g.b1}`, "    i32x4.shr_u");
        } else if (g.hashId === 4) {
          ops.push(
            "    local.get $KeysVec",
            `    i32.const ${mulA}`,
            "    i32x4.splat",
            "    i32x4.mul",
            "    local.set $TmpVec",
            "    local.get $TmpVec",
            `    i32.const ${rot}`,
            "    i32x4.shr_u",
            "    local.get $TmpVec",
            `    i32.const ${(32 - rot) & 31}`,
            "    i32x4.shl",
            "    v128.or",
            `    i32.const ${mulB}`,
            "    i32x4.splat",
            "    i32x4.mul"
          );
          if (!g.isFastRange && g.b1 !== 0) ops.push(`    i32.const ${g.b1}`, "    i32x4.shr_u");
        } else if (g.hashId === 5) {
          ops.push(
            "    local.get $KeysVec",
            "    local.get $KeysVec",
            `    i32.const ${rot}`,
            "    i32x4.shr_u",
            "    v128.xor",
            `    i32.const ${mulA}`,
            "    i32x4.splat",
            "    i32x4.mul"
          );
          if (!g.isFastRange && g.b1 !== 0) ops.push(`    i32.const ${g.b1}`, "    i32x4.shr_u");
        } else {
          ops.push(
            "    local.get $KeysVec",
            `    i32.const ${mulA}`,
            "    i32x4.splat",
            "    i32x4.mul",
            "    local.tee $TmpVec",
            "    local.get $TmpVec",
            `    i32.const ${rot}`,
            "    i32x4.shr_u",
            "    v128.xor",
            `    i32.const ${mulB}`,
            "    i32x4.splat",
            "    i32x4.mul"
          );
          if (!g.isFastRange && g.b1 !== 0) ops.push(`    i32.const ${g.b1}`, "    i32x4.shr_u");
        }

        if (g.isFastRange) {
          ops.push(
            "    ;; 4-wide FastRange32 -> ARM64 NEON UMULL + UMULL2 + UZP2",
            "    local.tee $TmpVec",
            `    local.get ${bankVar}`,
            "    i64x2.extmul_low_i32x4_u",
            "    local.get $TmpVec",
            `    local.get ${bankVar}`,
            "    i64x2.extmul_high_i32x4_u",
            "    i8x16.shuffle 4 5 6 7 12 13 14 15 20 21 22 23 28 29 30 31"
          );
        }
        ops.push(`    i32.const ${g.elemShift}`, "    i32x4.shl", `    local.set ${outVar}`);
        return ops.join("\n");
      }

      const lines = [
        ...(g.keyBits === 64
          ? [
              ";; Note: 64-bit workloads downsize to u32[] first or use RawDog Scalar inline bit-run gather.",
            ]
          : []),
        `;; Linear WebAssembly SIMD128 stack instructions (inner 4-key vector loop body)`,
        `;; Hash: ${g.hashName} · Layout: ${g.graphName}`,
        "    local.get $Cursor",
        "    v128.load align=4",
        "    local.set $KeysVec",
        "",
        "    ;; Leg 1: 4 keys -> $V1Bytes",
        flatSimdLeg(false),
        "",
        "    ;; Leg 2: 4 keys -> $V2Bytes",
        flatSimdLeg(true),
        "",
        "    ;; Lane 0..3 immediate-offset Assigned[] loads (showing Lane 0; repeated for Lanes 1..3)",
        "    local.get $Acc",
        "    local.get $V1Bytes",
        "    i32x4.extract_lane 0",
        `    ${g.wasmLoadOp} offset=${b1Off} align=${g.wasmLoadAlign}`,
        "    local.get $V2Bytes",
        "    i32x4.extract_lane 0",
        `    ${g.wasmLoadOp} offset=${b2Off} align=${g.wasmLoadAlign}`,
        "    i32.add",
      ];
      if (g.indexMask !== 0xffffffff) {
        lines.push(`    i32.const ${hex32Wat(g.indexMask)}`, "    i32.and");
      }
      lines.push("    i32.add", "    local.set $Acc");
      return lines.join("\n");
    }

    function emitRawDogJsHexSample(g, isSimd) {
      const synth = synthesizeLiveRawDogBytes(g, isSimd);
      const s1 = hex32Wat(g.seeds[0]);
      const s2 = hex32Wat(g.seeds[1]);
      const b1Off = hex32Wat(g.bank1ByteOffset);
      const b2Off = hex32Wat(g.bank2ByteOffset);

      const jsLines = [
        ...(isSimd && g.keyBits === 64
          ? [
              "// Note: 64-bit workloads downsize to u32[] first or use RawDog Scalar inline bit-run gather.",
            ]
          : []),
        `// JavaScript bytecode emitter in rawdog-wasm-jit.mjs (${g.hashName} · ${g.graphName})`,
        `// Packs opcodes + signed/unsigned LEB128 immediates directly into a Uint8Array:`,
        "const code = [];",
      ];

      if (isSimd) {
        jsLines.push(
          "code.push(OP_LOCAL_GET, cursorLocal);",
          "emitSimdOp(code, SIMD_V128_LOAD); code.push(0x02, 0x00);",
          "code.push(OP_LOCAL_SET, keysVecLocal);",
          `// Leg 1 & Leg 2 SIMD128 (${s1}, ${s2}${g.isFastRange ? `, Bank1=${g.bank1}, Bank2=${g.bank2}` : ""}):`,
          "emitSimd128VertexByteOffsets(code, desc, false, keysVecLocal, tmpVecLocal, v1VecLocal, bank1VecLocal);",
          "emitSimd128VertexByteOffsets(code, desc, true,  keysVecLocal, tmpVecLocal, v2VecLocal, bank2VecLocal);",
          "for (let lane = 0; lane < 4; lane++) {",
          "  code.push(OP_LOCAL_GET, accLocal);",
          `  code.push(OP_LOCAL_GET, v1VecLocal); emitSimdOp(code, SIMD_I32X4_EXTRACT_LANE); code.push(lane);`,
          `  emitTableLoad(code, ${g.assignedBytes === 2}, ${b1Off});`,
          `  code.push(OP_LOCAL_GET, v2VecLocal); emitSimdOp(code, SIMD_I32X4_EXTRACT_LANE); code.push(lane);`,
          `  emitTableLoad(code, ${g.assignedBytes === 2}, ${b2Off});`,
          "  code.push(OP_I32_ADD);",
          ...(g.indexMask !== 0xffffffff
            ? [`  emitI32Const(code, ${hex32Wat(g.indexMask)}); code.push(OP_I32_AND);`]
            : []),
          "  code.push(OP_I32_ADD, OP_LOCAL_SET, accLocal);",
          "}",
          "const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), { env: { memory } });"
        );
      } else {
        jsLines.push(
          `// Leg 1 (${s1}, offset=${b1Off}) + Leg 2 (${s2}, offset=${b2Off}):`,
          "emitLoadedLeg(false); // pushes Assigned[V1] via immediate base offset",
          "emitLoadedLeg(true);  // pushes Assigned[V2] via immediate base offset",
          "code.push(OP_I32_ADD);",
          ...(g.indexMask !== 0xffffffff
            ? [`emitI32Const(code, ${hex32Wat(g.indexMask)}); code.push(OP_I32_AND);`]
            : []),
          "const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), { env: { memory } });"
        );
      }

      if (synth && synth.bytes) {
        const bytes = synth.bytes;
        const maxShow = Math.min(bytes.length, 256);
        jsLines.push(
          "",
          `/* Live Synthesized .wasm Binary (${synth.byteLength} bytes total; showing first ${maxShow} bytes):`,
          ` *   0x0000..0x0007 = 00 61 73 6d 01 00 00 00 ("\\0asm" WebAssembly v1 magic + version)`
        );
        for (let off = 0; off < maxShow; off += 16) {
          const slice = Array.from(bytes.subarray(off, Math.min(maxShow, off + 16)))
            .map((b) => b.toString(16).padStart(2, "0"))
            .join(" ");
          jsLines.push(` *   0x${off.toString(16).padStart(4, "0")}: ${slice}`);
        }
        if (bytes.length > maxShow) {
          jsLines.push(` *   ... (${bytes.length - maxShow} remaining code-section bytes)`);
        }
        jsLines.push(" */");
      }
      return jsLines.join("\n");
    }

    function buildVariantCodeSpec() {
      const tierSpec =
        CODE_TIER_SPECS.find((t) => t.id === state.codeTierId) ||
        CODE_TIER_SPECS[0];
      const g = resolveChmCodeGeometry(state.codeHashId, state.codeLayoutId);

      if (tierSpec.id === "rawdog_wasm_simd128") {
        const view = state.rawdogView;
        const code =
          view === "c_equiv"
            ? emitRawDogSimdCEquivSample(g)
            : view === "wat_flat"
              ? emitRawDogSimdFlatWatSample(g)
              : view === "js_hex"
                ? emitRawDogJsHexSample(g, true)
                : emitRawDogSimdWatSample(g);
        const lang =
          view === "c_equiv" ? "c" : view === "js_hex" ? "js" : "wat";
        const langBadge =
          view === "c_equiv"
            ? "C11 Equivalent · <wasm_simd128.h>"
            : view === "wat_flat"
              ? "WebAssembly · Linear Stack Ops"
              : view === "js_hex"
                ? "JS Bytecode Emitter + .wasm Hex"
                : "WAT · Folded S-Expressions";
        return {
          tierSpec,
          g,
          lang,
          langBadge,
          isRawDog: true,
          isLive: g.isLive,
          description:
            `Bakes <code>${g.hashName}</code> seeds, <code>${g.graphName}</code> bank sizes, and linear-memory base offsets directly into a 4-wide <code>wasm-simd128</code> loop in memory (&lt;0.3 ms)—bypassing mobile OS <code>mmap(PROT_EXEC)</code> limits.`,
          code,
        };
      }
      if (tierSpec.id === "rawdog_wasm_scalar") {
        const view = state.rawdogView;
        const code =
          view === "c_equiv"
            ? emitRawDogScalarCEquivSample(g)
            : view === "wat_flat"
              ? emitRawDogScalarFlatWatSample(g)
              : view === "js_hex"
                ? emitRawDogJsHexSample(g, false)
                : emitRawDogScalarWatSample(g);
        const lang =
          view === "c_equiv" ? "c" : view === "js_hex" ? "js" : "wat";
        const langBadge =
          view === "c_equiv"
            ? "C11 Equivalent · Baked Immediates"
            : view === "wat_flat"
              ? "WebAssembly · Linear Stack Ops"
              : view === "js_hex"
                ? "JS Bytecode Emitter + .wasm Hex"
                : "WAT · Folded S-Expressions";
        return {
          tierSpec,
          g,
          lang,
          langBadge,
          isRawDog: true,
          isLive: g.isLive,
          description:
            `Single-key &amp; pointer-chase WebAssembly bytecode synthesized in memory for <code>${g.hashName}</code> (<code>${g.graphName}</code>), folding <code>Bank1</code> &amp; <code>Bank2</code> base pointers directly into <code>${g.wasmLoadOp} offset=...</code> immediates.`,
          code,
        };
      }
      if (tierSpec.id === "aot_c_wasm_simd128") {
        return {
          tierSpec,
          g,
          isLive: g.isLive,
          description:
            `Offline Cutler Normal Form C11 lookup for <code>${g.hashName}</code> (<code>${g.graphName}</code>) compiled ahead-of-time with LLVM <code>wasm32</code> <code>-O3 -msimd128</code>.`,
          code: emitAotC11Sample(g),
        };
      }
      if (tierSpec.id === "generic_wasm_chm01") {
        return {
          tierSpec,
          g,
          isLive: g.isLive,
          description:
            `Table-driven reference oracle in <code>perfecthash-core.wasm</code>: flexible for any runtime table without JIT compilation, at the cost of descriptor loads and hash-dispatch branches.`,
          code: emitGenericChmC11Sample(g),
        };
      }
      const liveRep = getMatchingLiveReport(g.dsInfo);
      if (tierSpec.id === "compact_pilot_wasm") {
        return {
          tierSpec,
          g,
          isLive: Boolean(liveRep?.compactPilotTable),
          description:
            `Two-level bucket-pilot minimal perfect hash (<code>PilotMphf</code>): packs <code>uint8_t Pilots[]</code> + tiny overflow <code>Remap[]</code> into ~2.55–2.68 bits/key while handling full-entropy 64-bit keys directly.`,
          code: emitCompactPilotC11Sample(),
        };
      }
      if (tierSpec.id === "baseline_wasm_flathash") {
        return {
          tierSpec,
          g,
          isLive: Boolean(liveRep),
          description:
            `Fair <code>-O3</code> in-WASM open-addressed baseline at &le;50% load factor: requires storing full keys alongside values to resolve probe collisions (~112+ bits/key).`,
          code: emitFlatHashC11Sample(),
        };
      }
      if (tierSpec.id === "baseline_wasm_bsearch") {
        return {
          tierSpec,
          g,
          isLive: Boolean(liveRep),
          description:
            `Compact sorted-key array (<code>32</code> or <code>64</code> bits/key) with branchless lower-bound steps (<code>O(log N)</code> dependent memory loads per lookup).`,
          code: emitBinarySearchC11Sample(),
        };
      }
      return {
        tierSpec,
        g,
        isLive: Boolean(liveRep),
        description:
          `Browser JavaScript engine's built-in hash map (<code>Map.prototype.get</code>)—convenient for general app state, but ~15–45x slower and ~10x larger than <code>PerfectHash</code> WASM.`,
        code: emitJsMapSample(),
      };
    }

    function renderCodeExplorerInner() {
      const spec = buildVariantCodeSpec();
      const { tierSpec, g } = spec;
      const activeLang = spec.lang || tierSpec.lang;
      const activeLangBadge = spec.langBadge || tierSpec.langBadge;
      const highlightedHtml = highlightCodeToHtml(spec.code, activeLang);

      const tierButtonsHtml = CODE_TIER_SPECS.map(
        (t) =>
          `<button type="button" role="tab" class="ph-bench-code-tier-btn" data-phb-code-tier="${escapeHtml(
            t.id
          )}" aria-selected="${state.codeTierId === t.id}">${escapeHtml(
            t.tabLabel
          )}</button>`
      ).join("");

      const rawdogViewRowHtml = spec.isRawDog
        ? `
            <div class="ph-bench-code-subrow" role="group" aria-label="Select RawDog-WASM code representation">
              <span class="ph-bench-code-sublabel">Code View:</span>
              ${RAWDOG_VIEW_SPECS.map(
                (v) =>
                  `<button type="button" class="ph-bench-code-subpill" data-phb-rawdog-view="${escapeHtml(
                    v.id
                  )}" aria-pressed="${state.rawdogView === v.id}">${escapeHtml(
                    v.label
                  )}</button>`
              ).join("")}
            </div>
        `
        : "";

      const chmSubControlsHtml = tierSpec.isChm
        ? `
          <div class="ph-bench-code-subcontrols">
            ${rawdogViewRowHtml}
            <div class="ph-bench-code-subrow" role="group" aria-label="Inspect curated hash variant">
              <span class="ph-bench-code-sublabel">Hash Variant:</span>
              ${HASH_CATALOG.map(
                (h) =>
                  `<button type="button" class="ph-bench-code-subpill" data-phb-code-hash="${
                    h.id
                  }" aria-pressed="${state.codeHashId === h.id}">${escapeHtml(
                    h.name
                  )}</button>`
              ).join("")}
            </div>
            <div class="ph-bench-code-subrow" role="group" aria-label="Inspect Chm01 graph layout">
              <span class="ph-bench-code-sublabel">Graph Layout:</span>
              ${Object.values(LAYOUT_CATALOG)
                .map(
                  (l) =>
                    `<button type="button" class="ph-bench-code-subpill" data-phb-code-layout="${escapeHtml(
                      l.id
                    )}" aria-pressed="${state.codeLayoutId === l.id}">${escapeHtml(
                      l.graphName
                    )}</button>`
                )
                .join("")}
            </div>
          </div>
        `
        : "";

      const statusChipHtml = spec.isLive
        ? `<span class="ph-bench-code-chip ph-bench-code-chip-live">Live Solved Constants${
            tierSpec.isChm && g.solveAttempts
              ? ` (${g.solveAttempts} ${g.solveAttempts === 1 ? "try" : "tries"})`
              : ""
          }</span>`
        : `<span class="ph-bench-code-chip">Canonical Preview Constants</span>`;

      return `
        <div class="ph-bench-code-top">
          <div class="ph-bench-code-heading-row">
            <h3 class="ph-bench-code-title">Variant Kernel Code Explorer</h3>
            <div class="ph-bench-code-status-row">
              ${statusChipHtml}
              <span class="ph-bench-code-chip">${escapeHtml(activeLangBadge)}</span>
            </div>
          </div>
          <div class="ph-bench-code-tier-tabs" role="tablist" aria-label="Execution tier code samples">
            ${tierButtonsHtml}
          </div>
          ${chmSubControlsHtml}
        </div>
        <div class="ph-bench-code-toolbar">
          <div class="ph-bench-code-desc">${spec.description}</div>
          <div class="ph-bench-code-toolbar-right">
            <button type="button" class="ph-bench-code-copy-btn" data-phb-copy-code>Copy Code</button>
          </div>
        </div>
        <pre class="ph-bench-code-pre"><code class="language-${escapeHtml(
          activeLang
        )}">${highlightedHtml}</code></pre>
      `;
    }

    function renderCodeExplorerSection() {
      return `<div class="ph-bench-code-box" id="phb-code-explorer">${renderCodeExplorerInner()}</div>`;
    }

    function updateCodeExplorerDom() {
      const box = host.querySelector("#phb-code-explorer");
      if (!box) return;
      box.innerHTML = renderCodeExplorerInner();
      bindCodeExplorerListeners();
    }

    function bindCodeExplorerListeners() {
      const box = host.querySelector("#phb-code-explorer");
      if (!box) return;

      box.querySelectorAll("[data-phb-code-tier]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.codeTierId = btn.getAttribute("data-phb-code-tier");
          updateCodeExplorerDom();
        });
      });

      box.querySelectorAll("[data-phb-code-hash]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.codeHashId = Number(btn.getAttribute("data-phb-code-hash")) || 5;
          updateCodeExplorerDom();
        });
      });

      box.querySelectorAll("[data-phb-rawdog-view]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.rawdogView =
            btn.getAttribute("data-phb-rawdog-view") || "c_equiv";
          updateCodeExplorerDom();
        });
      });

      box.querySelectorAll("[data-phb-code-layout]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.codeLayoutId =
            btn.getAttribute("data-phb-code-layout") || "fastrange";
          updateCodeExplorerDom();
        });
      });

      const copyBtn = box.querySelector("[data-phb-copy-code]");
      if (copyBtn) {
        copyBtn.addEventListener("click", async () => {
          const spec = buildVariantCodeSpec();
          const activeLang = spec.lang || spec.tierSpec.lang;
          try {
            if (!navigator.clipboard || !navigator.clipboard.writeText) {
              throw new Error("Clipboard unavailable");
            }
            await navigator.clipboard.writeText(spec.code);
            copyBtn.textContent = "Copied!";
          } catch {
            const ext =
              activeLang === "wat"
                ? "wat"
                : activeLang === "js"
                  ? "js"
                  : "c";
            downloadBlob(`perfecthash-${spec.tierSpec.id}.${ext}`, "text/plain", spec.code);
            copyBtn.textContent = "Downloaded!";
          }
          setTimeout(() => {
            if (copyBtn.isConnected) copyBtn.textContent = "Copy Code";
          }, 1800);
        });
      }
    }

    function bindCodeJumpListeners() {
      host.querySelectorAll("[data-phb-jump-code]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const rowId = btn.getAttribute("data-phb-jump-code") || "";
          if (rowId.startsWith("sweep_")) {
            const hashName = rowId.slice("sweep_".length);
            const foundHash = HASH_CATALOG.find((h) => h.name === hashName);
            if (foundHash) {
              state.codeHashId = foundHash.id;
            }
            const repRow = state.report?.results?.find((r) => r.id === rowId);
            if (repRow && repRow.sweepBaseTierId) {
              state.codeTierId = repRow.sweepBaseTierId;
            } else {
              const curSpec = CODE_TIER_SPECS.find(
                (t) => t.id === state.codeTierId
              );
              if (!curSpec || !curSpec.isChm) {
                state.codeTierId = state.simdSupported
                  ? "rawdog_wasm_simd128"
                  : "rawdog_wasm_scalar";
              }
            }
          } else if (CODE_TIER_SPECS.some((t) => t.id === rowId)) {
            state.codeTierId = rowId;
          }
          updateCodeExplorerDom();
          const box = host.querySelector("#phb-code-explorer");
          if (box) {
            box.scrollIntoView({ behavior: "smooth", block: "nearest" });
          }
        });
      });
    }

    function render() {
      const datasetOptionsHtml = [
        ...BUNDLED_DATASETS.map(
          (d) =>
            `<option value="${escapeHtml(d.id)}" ${
              state.datasetId === d.id ? "selected" : ""
            }>${escapeHtml(d.label)}</option>`
        ),
        state.customUpload
          ? `<option value="custom" ${
              state.datasetId === "custom" ? "selected" : ""
            }>Uploaded: ${escapeHtml(state.customUpload.fileName)} (${state.customUpload.count.toLocaleString()} keys)</option>`
          : "",
      ].join("");

      const hashOptionsHtml = HASH_CATALOG.map(
        (h) =>
          `<option value="${h.id}" ${
            state.hashFunctionId === h.id ? "selected" : ""
          }>${escapeHtml(h.name)}</option>`
      ).join("");

      const layoutOptionsHtml = Object.values(LAYOUT_CATALOG)
        .map(
          (l) =>
            `<option value="${escapeHtml(l.id)}" ${
              state.layoutId === l.id ? "selected" : ""
            }>${escapeHtml(l.label)}</option>`
        )
        .join("");

      const presetOptionsHtml = Object.values(BENCHMARK_PRESETS)
        .map(
          (p) =>
            `<option value="${escapeHtml(p.id)}" ${
              state.presetId === p.id ? "selected" : ""
            }>${escapeHtml(p.label)}</option>`
        )
        .join("");

      host.classList.add("ph-bench-js-active");
      host.innerHTML = `
        <div class="ph-bench-host">
          <div class="ph-bench-topbar">
            <div>
              <p class="ph-bench-eyebrow">On-Device WebAssembly Benchmark Lab</p>
              <h2 class="ph-bench-title">Mobile, Tablet &amp; Browser PerfectHash Eval</h2>
            </div>
            <div class="ph-bench-badges">
              <span class="ph-bench-badge ph-bench-badge-accent">${escapeHtml(
                envInfo.os
              )} · ${escapeHtml(envInfo.browserEngine)}</span>
              <span class="ph-bench-badge ${
                state.simdSupported ? "ph-bench-badge-ok" : ""
              }">SIMD128: ${state.simdSupported ? "Active (v128)" : "Scalar"}</span>
              ${
                envInfo.cores
                  ? `<span class="ph-bench-badge">${envInfo.cores} Logical Cores</span>`
                  : ""
              }
              <span class="ph-bench-badge">${
                state.workerReady ? "Worker Ready" : "Loading WASM..."
              }</span>
            </div>
          </div>

          <div class="ph-bench-suite-tabs" role="group" aria-label="Benchmark suite mode">
            <button type="button" class="ph-bench-suite-tab" data-phb-suite="tier_matrix" aria-pressed="${
              state.suiteMode === "tier_matrix"
            }">
              Execution Tier Matrix (AOT vs RawDog-WASM JIT vs CompactPilot vs JS Map)
            </button>
            <button type="button" class="ph-bench-suite-tab" data-phb-suite="hash_sweep" aria-pressed="${
              state.suiteMode === "hash_sweep"
            }" ${
              sweepUnavailableReason()
                ? `disabled title="${escapeHtml(sweepUnavailableReason())}"`
                : ""
            }>
              6-Hash Family Sweep (Compare All 6 Curated Hashes on Device)
            </button>
          </div>

          <div class="ph-bench-controls">
            <div class="ph-bench-field">
              <label for="phb-dataset">Key Set / Workload</label>
              <select id="phb-dataset" ${state.running ? "disabled" : ""}>
                ${datasetOptionsHtml}
              </select>
            </div>

            <div class="ph-bench-field">
              <label for="phb-layout">Chm01 Graph Layout</label>
              <select id="phb-layout" ${
                state.running ||
                (state.datasetId === "custom" &&
                  state.customUpload?.kind === "bundle" &&
                  state.suiteMode === "tier_matrix")
                  ? "disabled"
                  : ""
              }>
                ${layoutOptionsHtml}
              </select>
            </div>

            <div class="ph-bench-field">
              <label for="phb-hash">Curated Hash Function</label>
              <select id="phb-hash" ${
                state.running ||
                state.suiteMode === "hash_sweep" ||
                (state.datasetId === "custom" &&
                  state.customUpload?.kind === "bundle")
                  ? "disabled"
                  : ""
              }>
                ${hashOptionsHtml}
              </select>
            </div>

            <div class="ph-bench-field">
              <label for="phb-preset">Thermal / Precision Preset</label>
              <select id="phb-preset" ${state.running ? "disabled" : ""}>
                ${presetOptionsHtml}
              </select>
            </div>

            <div class="ph-bench-field">
              <label for="phb-contract">Probe Contract</label>
              <select id="phb-contract" ${state.running ? "disabled" : ""}>
                <option value="both" ${
                  state.contractMode === "both" ? "selected" : ""
                }>Throughput + Dependent Latency</option>
                <option value="throughput" ${
                  state.contractMode === "throughput" ? "selected" : ""
                }>Throughput Only (Streaming Batch)</option>
                <option value="latency" ${
                  state.contractMode === "latency" ? "selected" : ""
                }>Latency Only (Pointer-Chasing)</option>
              </select>
            </div>

            <div class="ph-bench-field">
              <label for="phb-solve-cap">Solve Budget (MaxSolveAttempts)</label>
              <select id="phb-solve-cap" ${state.running ? "disabled" : ""}>
                ${[
                  [128, "128 attempts (Fast Probe)"],
                  [256, "256 attempts (Mobile Quick)"],
                  [512, "512 attempts (Xorshift Default)"],
                  [2048, "2,048 attempts (Extended)"],
                  [4096, "4,096 attempts (MSR / Rotate Default)"],
                ]
                  .map(
                    ([val, label]) =>
                      `<option value="${val}" ${
                        state.maxSolveAttempts === val ? "selected" : ""
                      }>${escapeHtml(label)}</option>`
                  )
                  .join("")}
              </select>
            </div>

            <div class="ph-bench-field">
              <label for="phb-device">Device Label (for Export)</label>
              <input id="phb-device" type="text" value="${escapeHtml(
                state.deviceName
              )}" placeholder="e.g. iPhone 17 Pro, iPad Pro M4, Pixel 9 Pro" ${
                state.running ? "disabled" : ""
              } />
            </div>

            <div class="ph-bench-upload-row">
              <label class="ph-bench-file-btn">
                <input id="phb-file" type="file" accept=".keys,.txt,.csv,.phwasm,.phwasm1,application/octet-stream,text/plain,text/csv" hidden ${
                  state.running ? "disabled" : ""
                } />
                Load Custom .keys / .txt / .phwasm
              </label>
              <span class="ph-bench-file-status">
                ${
                  state.customUpload
                    ? `Active custom file: <strong>${escapeHtml(
                        state.customUpload.fileName
                      )}</strong> (${state.customUpload.count.toLocaleString()} × ${
                        state.customUpload.keyBits
                      }-bit)`
                    : "Evaluates 100% locally in a dedicated Web Worker — zero data uploaded."
                }
              </span>
            </div>
          </div>

          <div class="ph-bench-actions">
            <button type="button" class="ph-bench-run-btn" data-phb-action="run" ${
              state.running ? "disabled" : ""
            }>
              ${
                state.running
                  ? "Running On-Device Benchmark..."
                  : state.suiteMode === "hash_sweep"
                    ? "Run 6-Hash Sweep on This Device"
                    : "Run PerfectHash WASM Benchmark"
              }
            </button>
            ${
              state.running
                ? `<button type="button" class="ph-bench-cancel-btn" data-phb-action="cancel">Cancel</button>`
                : ""
            }
          </div>

          ${
            state.running
              ? `
                <div class="ph-bench-progress-wrap" role="status" aria-live="polite">
                  <div class="ph-bench-progress-top">
                    <span data-phb-prog-text>${escapeHtml(
                      state.progress?.detail || "Starting Web Worker..."
                    )}</span>
                    <span data-phb-prog-pct>${state.progress?.percent || 2}%</span>
                  </div>
                  <div class="ph-bench-progress-track">
                    <div class="ph-bench-progress-fill" data-phb-prog-fill style="width:${
                      state.progress?.percent || 2
                    }%"></div>
                  </div>
                </div>
              `
              : ""
          }

          ${
            state.error
              ? `<div class="ph-bench-alert ph-bench-alert-err" role="alert"><strong>Error:</strong> ${escapeHtml(
                  state.error
                )}</div>`
              : ""
          }

          ${renderResultsSection()}
          ${renderCodeExplorerSection()}
        </div>
      `;

      // Bind interactive listeners
      bindCodeExplorerListeners();
      bindCodeJumpListeners();

      host.querySelectorAll("[data-phb-suite]").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (state.running) return;
          state.suiteMode = btn.getAttribute("data-phb-suite");
          if (!state.solveCapEditedByUser) {
            state.maxSolveAttempts = recommendedSolveAttempts(
              state.suiteMode,
              state.hashFunctionId
            );
          }
          syncUrlQuery();
          render();
        });
      });

      const dsSel = host.querySelector("#phb-dataset");
      if (dsSel) {
        dsSel.addEventListener("change", () => {
          state.datasetId = dsSel.value;
          if (state.suiteMode === "hash_sweep" && sweepUnavailableReason()) {
            state.suiteMode = "tier_matrix";
          }
          const ds = BUNDLED_DATASETS.find((d) => d.id === state.datasetId);
          if (ds) {
            if (ds.defaultHashId) {
              state.hashFunctionId = ds.defaultHashId;
              state.codeHashId = ds.defaultHashId;
            }
            if (ds.defaultLayout) {
              state.layoutId = ds.defaultLayout;
              state.codeLayoutId = ds.defaultLayout;
            }
            if (ds.pilotOnly) {
              state.codeTierId = "compact_pilot_wasm";
            }
          }
          if (!state.solveCapEditedByUser) {
            state.maxSolveAttempts = recommendedSolveAttempts(
              state.suiteMode,
              state.hashFunctionId
            );
          }
          syncUrlQuery();
          render();
        });
      }

      const laySel = host.querySelector("#phb-layout");
      if (laySel) {
        laySel.addEventListener("change", () => {
          state.layoutId = laySel.value;
          state.codeLayoutId = laySel.value;
          syncUrlQuery();
          updateCodeExplorerDom();
        });
      }

      const hashSel = host.querySelector("#phb-hash");
      if (hashSel) {
        hashSel.addEventListener("change", () => {
          state.hashFunctionId = Number(hashSel.value);
          state.codeHashId = state.hashFunctionId;
          if (!state.solveCapEditedByUser) {
            state.maxSolveAttempts = recommendedSolveAttempts(
              state.suiteMode,
              state.hashFunctionId
            );
            const capEl = host.querySelector("#phb-solve-cap");
            if (capEl) capEl.value = String(state.maxSolveAttempts);
          }
          syncUrlQuery();
          updateCodeExplorerDom();
        });
      }

      const preSel = host.querySelector("#phb-preset");
      if (preSel) {
        preSel.addEventListener("change", () => {
          state.presetId = preSel.value;
          syncUrlQuery();
        });
      }

      const conSel = host.querySelector("#phb-contract");
      if (conSel) {
        conSel.addEventListener("change", () => {
          state.contractMode = conSel.value;
        });
      }

      const capSel = host.querySelector("#phb-solve-cap");
      if (capSel) {
        capSel.addEventListener("change", () => {
          state.maxSolveAttempts = Number(capSel.value) || 512;
          state.solveCapEditedByUser = true;
          syncUrlQuery();
        });
      }

      const switchClassicBtn = host.querySelector(
        '[data-phb-action="switch-classic-sweep"]'
      );
      if (switchClassicBtn) {
        switchClassicBtn.addEventListener("click", () => {
          if (state.running) return;
          state.layoutId = "classic";
          state.codeLayoutId = "classic";
          state.suiteMode = "hash_sweep";
          if (!state.solveCapEditedByUser) {
            state.maxSolveAttempts = recommendedSolveAttempts(
              state.suiteMode,
              state.hashFunctionId
            );
          }
          syncUrlQuery();
          handleRun();
        });
      }

      const devInp = host.querySelector("#phb-device");
      if (devInp) {
        devInp.addEventListener("input", () => {
          state.deviceName = devInp.value;
          state.deviceEditedByUser = true;
        });
      }

      const fileInp = host.querySelector("#phb-file");
      if (fileInp) {
        fileInp.addEventListener("change", () => {
          if (fileInp.files && fileInp.files[0]) {
            handleFileUpload(fileInp.files[0]);
          }
        });
      }

      const runBtn = host.querySelector('[data-phb-action="run"]');
      if (runBtn) runBtn.addEventListener("click", handleRun);

      const cancelBtn = host.querySelector('[data-phb-action="cancel"]');
      if (cancelBtn) cancelBtn.addEventListener("click", handleCancel);

      host.querySelectorAll("[data-phb-metric]").forEach((pill) => {
        pill.addEventListener("click", () => {
          state.chartMetric = pill.getAttribute("data-phb-metric");
          render();
        });
      });

      const shareBtn = host.querySelector('[data-phb-action="share"]');
      if (shareBtn) shareBtn.addEventListener("click", handleShare);

      const copyMdBtn = host.querySelector('[data-phb-action="copy-md"]');
      if (copyMdBtn) copyMdBtn.addEventListener("click", handleCopyMarkdown);

      const dlJsonBtn = host.querySelector('[data-phb-action="dl-json"]');
      if (dlJsonBtn) {
        dlJsonBtn.addEventListener("click", () => {
          if (!state.report) return;
          const slug = state.deviceName
            .toLowerCase()
            .replace(/[^a-z0-9]+/g, "-")
            .replace(/^-|-$/g, "") || "device";
          const payload = JSON.stringify(
            {
              device: {
                deviceName: state.deviceName,
                os: envInfo.os,
                browserEngine: envInfo.browserEngine,
                cores: envInfo.cores,
                userAgent: navigator.userAgent,
              },
              ...state.report,
            },
            null,
            2
          );
          downloadBlob(
            `perfecthash-wasm-${slug}-${state.report.dataset.id}.json`,
            "application/json",
            payload
          );
          showToast("Downloaded JSON report!");
        });
      }

      const dlCsvBtn = host.querySelector('[data-phb-action="dl-csv"]');
      if (dlCsvBtn) {
        dlCsvBtn.addEventListener("click", () => {
          if (!state.report) return;
          const csv = formatLeaderboardCsv(state.report, {
            deviceName: state.deviceName,
            os: envInfo.os,
          });
          downloadBlob("results.csv", "text/csv", csv);
          showToast("Downloaded leaderboard results.csv!");
        });
      }
    }

    render();
    window.PerfectHashBenchmark = {
      getState: () => ({ ...state }),
      run: handleRun,
    };
  }

  const TERM_TOOLTIPS = {
    "oracle-parity": {
      eyebrow: "Plain-English Guide · Correctness Check",
      title: "100% Bijective Oracle Parity",
      html: `
        <p>Before the stopwatch starts, we verify that every key gets its own unique slot and that every fast lookup engine produces the exact same answers as a simple reference implementation:</p>
        <ul>
          <li><strong>Bijective (strict one-to-one mapping):</strong> A perfect hash table gives every key in your set its own dedicated slot, with <strong>zero collisions</strong> (two keys never share a slot) and <strong>zero out-of-bounds slots</strong>. Before timing begins, the checker looks up every single key and marks off a checklist of slots to prove none are duplicated or invalid.</li>
          <li><strong>Oracle (the trusted reference answer):</strong> In software testing, an <em>oracle</em> is a simple, easy-to-audit implementation used as the source of truth. Here, the straightforward C table lookup (<code>Generic Chm01</code>) serves as the oracle.</li>
          <li><strong>Parity (every engine agrees 100%):</strong> Faster tiers like <code>RawDog-WASM</code> build custom WebAssembly machine code on the fly in your browser, including vector instructions (<code>SIMD</code>) that hash four keys at once. Before any speed numbers are recorded, every active <code>Chm01</code> engine runs the same test queries and must match the reference oracle's combined result bit for bit.</li>
        </ul>
        <p><strong>Why we check this:</strong> Generating custom binary code at runtime is fast, but a subtle bit-shift or lane-ordering bug could silently compute wrong slot numbers. Proving one-to-one uniqueness and exact cross-engine agreement first ensures every speedup shown on the chart is real.</p>
      `,
    },
    "abba-passes": {
      eyebrow: "Plain-English Guide · Fair Mobile Timing",
      title: "Thermally Calibrated Interleaved AB/BA Passes",
      html: `
        <p>Phones and browsers change speed while a benchmark runs, so we warm up the chip, size each sample to outrun browser timer rounding, and alternate forward and reverse test passes so heat slowdown cannot favor whichever engine ran first:</p>
        <ul>
          <li><strong>1. Warmup &amp; Fast-Core Ramp (200–360 ms):</strong> Browsers first run WebAssembly in a quick starter compiler while optimizing it into faster machine code in the background. Meanwhile, phones and tablets start light tasks on low-power battery-saver cores before moving sustained work onto their fastest CPU cores. Running all engines untimed first lets both finish ramping up before measurement starts.</li>
          <li><strong>2. Calibrated Sample Windows (&ge;35–80 ms each):</strong> For security reasons, web browsers intentionally round high-resolution timers to roughly <code>0.1–1 ms</code> so websites cannot abuse microsecond timing attacks. We automatically scale how many lookups each engine performs per pass so every sample lasts tens of milliseconds, keeping timer-rounding noise below ~1–2%.</li>
          <li><strong>3. Interleaved <code>AB/BA</code> Pass Order:</strong> Phones and tablets have no cooling fans. Under heavy load they warm up within seconds and automatically lower their processor clock speed to stay cool (<em>thermal throttling</em>). If Engine A ran all its trials first and Engine B ran all its trials second, Engine B would look artificially slower just because the device got warmer. Instead, Pass 1 tests engines forward (<code>A &rarr; B &rarr; C&hellip;</code>), Pass 2 tests them in reverse (<code>&hellip;C &rarr; B &rarr; A</code>), and so on across 5–9 passes.</li>
        </ul>
        <p><strong>Why we do this:</strong> Pairing forward (<code>AB</code>) and reverse (<code>BA</code>) passes gives every engine the same average chip temperature. Because every pass performs the exact same fixed lookup work, an engine cannot get lucky by doing less work; slower passes only happen when background browser tasks or heat slow the chip down. <strong>Best</strong> shows your device's unthrottled peak speed ceiling, while <strong>Median</strong>, <strong>IQR</strong> (middle-half spread), and <strong>Drift</strong> (first-half vs. second-half shift) show repeatable sustained speed.</p>
      `,
    },
  };

  function initTermTooltips() {
    const triggers = Array.from(document.querySelectorAll("[data-ph-tip]"));
    if (triggers.length === 0) return;

    let popover = null;
    let activeTrigger = null;
    let hideTimer = null;
    let lastTouchTs = 0;

    function clearHideTimer() {
      if (hideTimer) {
        clearTimeout(hideTimer);
        hideTimer = null;
      }
    }

    function closePopover() {
      clearHideTimer();
      if (activeTrigger) {
        activeTrigger.dataset.phPinned = "0";
        activeTrigger.setAttribute("aria-expanded", "false");
        activeTrigger.removeAttribute("aria-describedby");
        activeTrigger = null;
      }
      if (popover) {
        popover.remove();
        popover = null;
      }
    }

    function positionPopover(trigger) {
      if (!popover || !trigger) return;
      const margin = 12;
      const vw = document.documentElement.clientWidth || window.innerWidth;
      const vh = window.innerHeight;
      const rect = trigger.getBoundingClientRect();
      const popRect = popover.getBoundingClientRect();

      let left = rect.left + rect.width / 2 - popRect.width / 2;
      left = Math.max(margin, Math.min(left, vw - popRect.width - margin));

      let top = rect.bottom + 10;
      if (top + popRect.height > vh - margin && rect.top - popRect.height - 10 >= margin) {
        top = rect.top - popRect.height - 10;
      } else if (top + popRect.height > vh - margin) {
        top = Math.max(margin, vh - popRect.height - margin);
      }

      popover.style.left = `${Math.round(left)}px`;
      popover.style.top = `${Math.round(top)}px`;
    }

    function openPopover(trigger) {
      const key = trigger.getAttribute("data-ph-tip");
      const spec = TERM_TOOLTIPS[key];
      if (!spec) return;

      clearHideTimer();
      if (activeTrigger === trigger && popover) {
        positionPopover(trigger);
        return;
      }
      closePopover();

      activeTrigger = trigger;
      const popId = `ph-tip-pop-${key}`;
      trigger.setAttribute("aria-expanded", "true");
      trigger.setAttribute("aria-describedby", popId);

      popover = document.createElement("div");
      popover.id = popId;
      popover.className = "ph-tip-popover";
      popover.setAttribute("role", "dialog");
      popover.setAttribute("aria-label", spec.title);
      popover.innerHTML = `
        <div class="ph-tip-header">
          <div>
            <span class="ph-tip-eyebrow">${escapeHtml(spec.eyebrow)}</span>
            <h4 class="ph-tip-title">${escapeHtml(spec.title)}</h4>
          </div>
          <button type="button" class="ph-tip-close" aria-label="Close explanation">&times;</button>
        </div>
        <div class="ph-tip-body">${spec.html}</div>
      `;
      document.body.appendChild(popover);
      positionPopover(trigger);

      const closeBtn = popover.querySelector(".ph-tip-close");
      if (closeBtn) {
        closeBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          closePopover();
        });
      }
      popover.addEventListener("mouseenter", clearHideTimer);
      popover.addEventListener("mouseleave", () => {
        if (Date.now() - lastTouchTs < 600) return;
        if (activeTrigger && activeTrigger.dataset.phPinned === "1") return;
        hideTimer = setTimeout(closePopover, 150);
      });
    }

    triggers.forEach((trigger) => {
      trigger.addEventListener(
        "touchstart",
        () => {
          lastTouchTs = Date.now();
        },
        { passive: true }
      );

      trigger.addEventListener("mouseenter", () => {
        if (Date.now() - lastTouchTs < 600) return;
        openPopover(trigger);
      });

      trigger.addEventListener("mouseleave", () => {
        if (Date.now() - lastTouchTs < 600) return;
        if (trigger.dataset.phPinned === "1") return;
        clearHideTimer();
        hideTimer = setTimeout(closePopover, 160);
      });

      trigger.addEventListener("focus", () => {
        if (Date.now() - lastTouchTs < 600) return;
        openPopover(trigger);
      });

      trigger.addEventListener("blur", (ev) => {
        if (trigger.dataset.phPinned === "1") return;
        if (popover && ev.relatedTarget && popover.contains(ev.relatedTarget)) {
          return;
        }
        hideTimer = setTimeout(closePopover, 120);
      });

      trigger.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        if (activeTrigger === trigger && popover) {
          // On touch (or explicit click while already pinned), toggle closed;
          // if mouseenter just opened it <250ms ago on desktop, keep it open.
          if (Date.now() - lastTouchTs < 600 || trigger.dataset.phPinned === "1") {
            trigger.dataset.phPinned = "0";
            closePopover();
          } else {
            trigger.dataset.phPinned = "1";
          }
        } else {
          trigger.dataset.phPinned = "1";
          openPopover(trigger);
        }
      });

      trigger.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          if (activeTrigger === trigger && popover) {
            closePopover();
          } else {
            openPopover(trigger);
          }
        } else if (ev.key === "Escape") {
          closePopover();
        }
      });
    });

    document.addEventListener("click", (ev) => {
      if (!popover) return;
      if (popover.contains(ev.target)) return;
      if (activeTrigger && activeTrigger.contains(ev.target)) return;
      closePopover();
    });

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && popover) {
        closePopover();
      }
    });

    window.addEventListener("scroll", () => {
      if (popover && activeTrigger) {
        positionPopover(activeTrigger);
      }
    }, { passive: true });

    window.addEventListener("resize", () => {
      if (popover && activeTrigger) {
        positionPopover(activeTrigger);
      }
    });
  }

  function initAll() {
    initTermTooltips();
    document.querySelectorAll("[data-ph-benchmark]").forEach((host) => {
      mountBenchmarkApp(host).catch((err) => {
        host.innerHTML = `<div class="ph-bench-alert ph-bench-alert-err">Failed initializing PerfectHash WASM Benchmark: ${escapeHtml(
          err && err.message ? err.message : String(err)
        )}</div>`;
      });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
})();
