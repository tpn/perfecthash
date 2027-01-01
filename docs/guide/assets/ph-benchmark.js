// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
//
// Interactive WebAssembly Live Demo UI controller for
// https://perfecthash.trent.me/demo/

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
  const benchmarksDataUrl = new URL("../benchmarks/data.json", currentScriptUrl).href;

  const submitConfig = window.PERFECTHASH_DEMO_SUBMIT_CONFIG || {};
  const pendingKey = "ph-demo-pending";
  let sessionToken = "";

  // Remove OAuth credentials before initializing the demo or syncing its URL.
  function takeRedirect() {
    const url = new URL(location.href);
    const fragment = new URLSearchParams(url.hash.slice(1));
    const flow = url.searchParams.get("ph_flow");
    if (flow || fragment.has("ph-demo-token") || fragment.has("ph-demo-error")) {
      url.hash = "";
      url.searchParams.delete("ph_flow");
      history.replaceState(history.state, "", url);
    }
    // Keep only the non-secret flow identifier across a failed SDK load.
    // A reload must never accept a fresh token without its matching flow.
    const pendingFlow = flow || history.state?.phDemoFlow;
    if (!submitConfig.enabled || !/^[0-9a-f]{32}$/.test(pendingFlow)) return null;
    try {
      const pending = JSON.parse(sessionStorage.getItem(pendingKey));
      if (pending?.flow !== pendingFlow || pending.origin !== submitConfig.workerOrigin ||
          pending.commit !== submitConfig.perfecthashCommit || pending.until < Date.now()) {
        return null;
      }
      if (flow) {
        history.replaceState({ ...history.state, phDemoFlow: flow }, "");
        sessionToken = fragment.get("ph-demo-token") || "";
      }
      return { ...pending, error: flow && fragment.get("ph-demo-error") };
    } catch {
      return null;
    }
  }

  const redirectedRun = takeRedirect();

  function offerRestore(host) {
    host.innerHTML = `
      <div class="ph-bench-alert ph-bench-alert-err" role="alert">
        The demo could not load. Your run is saved in this tab.
        Reload to restore it. You may need to sign in again.
      </div>
      <button class="ph-bench-secondary-btn" type="button">Reload saved run</button>`;
    host.querySelector("button").addEventListener("click", () => location.reload());
  }

  function rendererHint() {
    // Keep only a coarse vendor hint. The full renderer can identify a device.
    try {
      const gl = document.createElement("canvas").getContext("webgl", {
        failIfMajorPerformanceCaveat: true,
      });
      const ext = gl?.getExtension("WEBGL_debug_renderer_info");
      const renderer = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : "";
      gl?.getExtension("WEBGL_lose_context")?.loseContext();
      if (/Apple/i.test(renderer)) return "Apple GPU";
      if (/Radeon|AMD/i.test(renderer)) return "AMD";
      return ["Intel", "NVIDIA", "Adreno", "Mali"].find((name) => renderer.includes(name)) || null;
    } catch {
      return null;
    }
  }

  function populateModels(select, device, localModel) {
    const apple = [1, 2, 3, 4].flatMap((generation) =>
      ["", " Pro", " Max", " Ultra"].map((suffix) => `Apple M${generation}${suffix}`)
    );
    const groups = [
      ["iPhone", ["iOS"], [
        "Apple iPhone 16 Pro (A18 Pro)", "Apple iPhone 16 Pro Max (A18 Pro)",
        "Apple iPhone 16 (A18)", "Apple iPhone 16 Plus (A18)",
        "Apple iPhone 15 Pro (A17 Pro)", "Apple iPhone 15 Pro Max (A17 Pro)",
        "Apple iPhone 14 Pro (A16)", "Apple iPhone 14 Pro Max (A16)",
        "Apple iPhone 15 (A16)", "Apple iPhone 15 Plus (A16)",
      ]],
      ["iPad", ["iPadOS"], [
        "Apple iPad Pro M4", "Apple iPad Air M3", "Apple iPad Air M2", "Apple iPad Pro M2",
      ]],
      ["Mac", ["macOS"], apple],
      ["Google Pixel", ["Android"], [
        "Google Pixel 8", "Google Pixel 8 Pro", "Google Pixel 9", "Google Pixel 9 Pro",
      ]],
      ["Samsung Galaxy", ["Android"], [
        "Samsung Galaxy S24 (Snapdragon 8 Gen 3)", "Samsung Galaxy S25 (Snapdragon 8 Elite)",
      ]],
      ["PC", ["Windows", "Linux"], [
        "AMD Ryzen 7000", "AMD Ryzen 9000", "Intel Core 13th Gen", "Intel Core 14th Gen",
        "Intel Core Ultra", "Qualcomm Snapdragon X Elite",
      ]],
    ];
    const gpu = device.webglRendererHint;
    const cores = device.hardwareConcurrency;
    // Coarse browser hints can rank choices but cannot identify a model.
    const placeholder = new Option("Choose your device or chip", "", true, true);
    placeholder.disabled = true;
    select.append(placeholder);
    const rank = (model) => {
      if (localModel && model.endsWith(localModel)) return 2;
      if (gpu && model.startsWith(gpu)) return 1;
      if (gpu === "Adreno" && model.includes("Snapdragon")) return 1;
      if (model.startsWith("Apple M") && cores >= 10 &&
          model.endsWith(cores >= 20 ? " Ultra" : " Pro")) return 1;
      if (model.includes("iPhone") && device.devicePixelRatio >= 3 &&
          Math.max(screen.height, screen.width) >= 920 && model.includes("Max")) return 1;
      return 0;
    };
    const available = groups.filter(([, systems]) =>
      systems.includes(device.os) || device.os === "WebAssembly");
    for (const [, , models] of available) models.sort((a, b) => rank(b) - rank(a));
    available.sort(([, , a], [, , b]) => rank(b[0]) - rank(a[0]));
    for (const [label, , models] of available) {
      const group = document.createElement("optgroup");
      group.label = label;
      for (const model of models) group.append(new Option(model, model));
      select.append(group);
    }
    select.append(new Option("Other (specify model)", "other"));
  }

  let turnstileReady;
  function loadTurnstile() {
    if (!turnstileReady) {
      turnstileReady = new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
        script.onload = () => resolve(window.turnstile);
        script.onerror = () => {
          turnstileReady = null;
          reject(new Error("Turnstile could not load. Check your connection and try again."));
        };
        document.head.append(script);
      });
    }
    return turnstileReady;
  }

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
          cls = text.includes("0x") ? "ph-tok-cn" : "ph-tok-num";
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
          cls = text.includes("0x") ? "ph-tok-cn" : "ph-tok-num";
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
          cls = text.includes("0x") ? "ph-tok-cn" : "ph-tok-num";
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

  function tipHeadingHtml(tipKey, label, extraAttr = "") {
    const attrPart = extraAttr ? ` ${extraAttr}` : "";
    return `<span role="button" tabindex="0" class="ph-term-tip ph-heading-tip" data-ph-tip="${escapeHtml(
      tipKey
    )}" aria-expanded="false"${attrPart}>${escapeHtml(label)}</span>`;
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
    // Test-only seam allowing node:test to inject wasm/js/perfecthash-wasm.mjs
    // before ph docs build stages assets/wasm/.
    const sdk = window.PERFECTHASH_WASM_SDK || (await import(sdkUrl));

    const {
      BUNDLED_DATASETS,
      HASH_CATALOG,
      LAYOUT_CATALOG,
      BENCHMARK_PRESETS,
      PerfectHashWasmEngine,
      compileRawDogWasmJit,
      defaultMaxSolveAttemptsForHash,
      evaluateSolveBudgetPolicy,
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
    // Each workload fixes its key count. Accept a count alone for direct links.
    const initialDsMeta =
      BUNDLED_DATASETS.find((d) => d.id === params.get("dataset")) ||
      BUNDLED_DATASETS.find((d) => (d.expectedCount ?? d.count) === Number(params.get("keys"))) ||
      BUNDLED_DATASETS[0];
    const initialDataset = params.get("dataset") === "custom" ? "custom" : initialDsMeta.id;
    function hashFromUrl(key) {
      return HASH_CATALOG.find(
        (h) =>
          h.name.toLowerCase() === (params.get(key) || "").toLowerCase() ||
          String(h.id) === params.get(key)
      );
    }
    const initialHashObj =
      hashFromUrl("hash") ||
      HASH_CATALOG.find((h) => h.id === (initialDsMeta?.defaultHashId || 5)) ||
      HASH_CATALOG.find((h) => h.id === 5);
    const initialLayout =
      LAYOUT_CATALOG[params.get("layout")]?.id ||
      initialDsMeta?.defaultLayout ||
      "fastrange";
    const initialPreset =
      BENCHMARK_PRESETS[params.get("preset")]?.id ||
      "standard";
    const initialSuite =
      params.get("suite") === "hash_sweep" && !initialDsMeta.pilotOnly ? "hash_sweep" : "tier_matrix";
    const parsedAttempts = Number(params.get("attempts"));
    const hasExplicitUrlAttempts =
      params.has("attempts") &&
      [128, 256, 512, 2048, 4096].includes(parsedAttempts);
    const initialMaxAttempts = hasExplicitUrlAttempts
      ? parsedAttempts
      : recommendedSolveAttempts(initialSuite, initialHashObj.id);

    const defaultTier = supportsWasmSimd128() ? "rawdog_wasm_simd128" : "rawdog_wasm_scalar";
    const state = {
      suiteMode: initialSuite, // "tier_matrix" | "hash_sweep"
      datasetId: initialDataset,
      hashFunctionId: initialHashObj.id,
      layoutId: initialLayout,
      presetId: initialPreset,
      maxSolveAttempts: initialMaxAttempts,
      solveCapEditedByUser: hasExplicitUrlAttempts,
      contractMode: ["throughput", "latency"].includes(params.get("contract"))
        ? params.get("contract") : "both",
      deviceName: params.get("device") ?? envInfo.suggestedName,
      deviceEditedByUser: params.has("device"),
      customUpload: null, // parsed output of parseKeysOrBundle
      uploadingFile: false,
      uploadRevision: 0,
      reportUploadRevision: 0,
      reportControlSnapshot: "",
      running: false,
      progress: null,
      error: null,
      report: null,
      hashSweepReports: null,
      sweepChmTables: {},
      codeTierId: CODE_TIER_SPECS.find((t) => t.id === params.get("tier"))?.id ||
        (initialDsMeta.pilotOnly ? "compact_pilot_wasm" : defaultTier),
      codeHashId: hashFromUrl("codeHash")?.id ?? initialHashObj.id,
      codeLayoutId: LAYOUT_CATALOG[params.get("codeLayout")]?.id || initialLayout,
      rawdogView: RAWDOG_VIEW_SPECS.find((v) => v.id === params.get("codeView"))?.id || "c_equiv",
      chartMetric: ["latency", "footprint"].includes(params.get("metric"))
        ? params.get("metric") : "throughput",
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

    let localModel = "";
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
            localModel = model;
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

    let officialBenchmarks =
      window.PERFECTHASH_BENCHMARKS_DATA &&
      typeof window.PERFECTHASH_BENCHMARKS_DATA === "object"
        ? window.PERFECTHASH_BENCHMARKS_DATA
        : null;
    let officialBenchmarksPromise = null;

    function roundNs2(value) {
      return Number(Number(value).toFixed(2));
    }

    function baseFleetCpuLabel(cpuModel) {
      const raw = String(cpuModel || "").trim();
      if (!raw) return "Reference CPU";
      if (/Pi\s*5/i.test(raw)) return "Raspberry Pi 5";
      if (/Jetson Orin Nano/i.test(raw)) return "Jetson Orin Nano";
      return raw
        .replace(/^AMD Ryzen Threadripper PRO\s+/i, "Threadripper PRO ")
        .replace(/^AMD Ryzen Threadripper\s+/i, "Threadripper ")
        .replace(/^Intel Xeon Platinum\s+/i, "Xeon ")
        .replace(/\s*\(ARM Neoverse-[^)]+\)/i, "")
        .replace(/\s*\(ARM Cortex-A78AE\)/i, "")
        .trim();
    }

    function formatFleetEntries(rawItems) {
      const baseCounts = new Map();
      for (const item of rawItems) {
        const base = baseFleetCpuLabel(item.cpuModel);
        baseCounts.set(base, (baseCounts.get(base) || 0) + 1);
      }
      return rawItems
        .map((item) => {
          const base = baseFleetCpuLabel(item.cpuModel);
          const needsOs = (baseCounts.get(base) || 0) > 1 && item.os;
          const shortLabel = needsOs ? `${base} (${item.os})` : base;
          const fullLabel = item.os
            ? `${item.cpuModel} (${item.os})`
            : String(item.cpuModel || base);
          return {
            ns: Number(item.ns),
            baseLabel: base,
            shortLabel,
            fullLabel,
          };
        })
        .sort((a, b) => a.ns - b.ns);
    }

    function extractEligibleFleetRows(rep) {
      if (!rep || !Array.isArray(rep.results)) return [];
      return rep.results
        .filter(
          (r) =>
            (r.family === "perfecthash_chm" || r.family === "perfecthash_pilot") &&
            r.throughput &&
            Number.isFinite(r.throughput.medianNsPerKey) &&
            r.throughput.medianNsPerKey > 0
        )
        .sort((a, b) => a.throughput.medianNsPerKey - b.throughput.medianNsPerKey);
    }

    function resolveFleetScaleTarget(rep) {
      const nKeys = Number(rep?.dataset?.numberOfKeys);
      if (!Number.isFinite(nKeys) || nKeys <= 0) return null;
      const scaleTargets = [
        [31016, "31K"],
        [100000, "100K"],
        [1000000, "1M"],
        [10000000, "10M"],
      ];
      let bestTarget = null;
      let bestLog2Dist = Infinity;
      for (const cand of scaleTargets) {
        const dist = Math.abs(Math.log2(nKeys / cand[0]));
        if (dist < bestLog2Dist) {
          bestLog2Dist = dist;
          bestTarget = cand;
        }
      }
      // Only rank against an official cohort when key count is within 2x of the
      // reference scale so L1-resident 4K or >20M custom key sets are not ranked
      // against non-comparable cache footprints.
      if (!bestTarget || bestLog2Dist > 1.0) return null;
      return bestTarget;
    }

    function ensureOfficialBenchmarksLoaded(rep = state.report) {
      if (officialBenchmarks || officialBenchmarksPromise) return;
      if (typeof fetch !== "function") return;
      if (extractEligibleFleetRows(rep).length === 0 || !resolveFleetScaleTarget(rep)) {
        return;
      }
      officialBenchmarksPromise = fetch(benchmarksDataUrl)
        .then((r) => (r && r.ok ? r.json() : null))
        .then((json) => {
          if (json && typeof json === "object") {
            officialBenchmarks = json;
            updateFleetStripDom();
          }
        })
        .catch(() => {
          // One-shot latch: keep /demo/ quiet when ../benchmarks/data.json is absent.
        });
    }

    function resolveOfficialFleetCohort(rep) {
      if (!officialBenchmarks || !rep) return null;
      const phTpRows = extractEligibleFleetRows(rep);
      if (phTpRows.length === 0) return null;
      const bestTarget = resolveFleetScaleTarget(rep);
      if (!bestTarget) return null;
      const [targetN, targetTag] = bestTarget;

      const leaderboard = Array.isArray(officialBenchmarks.leaderboard)
        ? officialBenchmarks.leaderboard
        : [];
      const scaleLadder = Array.isArray(officialBenchmarks.scalar_jit?.scale_ladder)
        ? officialBenchmarks.scalar_jit.scale_ladder
        : [];

      const seenFamilies = new Set();
      const candidateWinners = [];
      for (const row of phTpRows) {
        if (!seenFamilies.has(row.family)) {
          seenFamilies.add(row.family);
          candidateWinners.push(row);
        }
      }

      for (const candWinner of candidateWinners) {
        const isPilot = candWinner.family === "perfecthash_pilot";
        if (targetN !== 31016) {
          if (scaleLadder.length === 0) continue;
          const byPlatform = new Map();
          for (const row of scaleLadder) {
            if (Number(row.n_keys) !== targetN) continue;
            const isPilotRow = row.mode === "CompactPilot";
            if (isPilot !== isPilotRow) continue;
            const ns = Number(row.ns_per_key);
            if (!Number.isFinite(ns) || ns <= 0) continue;
            const osMatch = String(row.platform_label || "").match(/\(([^)]+)\)\s*$/);
            const os = row.os || (osMatch ? osMatch[1] : "");
            const key = String(
              row.platform_label ||
                (row.hw_id ? `${row.hw_id}:${os}` : "") ||
                row.cpu_model ||
                ""
            );
            if (!key) continue;
            const prev = byPlatform.get(key);
            if (!prev || ns < prev.ns) {
              byPlatform.set(key, {
                cpuModel: row.cpu_model || row.platform_label || key,
                os,
                ns,
              });
            }
          }
          if (byPlatform.size >= 4) {
            return {
              winner: candWinner,
              userNs: candWinner.throughput.medianNsPerKey,
              entries: formatFleetEntries([...byPlatform.values()]),
              cohortLabel: isPilot
                ? `/benchmarks/ ${targetTag} CompactPilot set`
                : `/benchmarks/ ${targetTag} set`,
              href: "../benchmarks/#tab=scalar",
            };
          }
          continue;
        }

        if (leaderboard.length === 0) continue;
        const metricKey = isPilot ? "pilot_31k_ns" : "best_ns";
        const items = leaderboard
          .filter((r) => Number.isFinite(Number(r[metricKey])) && Number(r[metricKey]) > 0)
          .map((r) => ({
            cpuModel: r.cpu_model || r.platform_slug || "CPU",
            os: r.os || "",
            ns: Number(r[metricKey]),
          }));
        if (items.length >= 4) {
          return {
            winner: candWinner,
            userNs: candWinner.throughput.medianNsPerKey,
            entries: formatFleetEntries(items),
            cohortLabel: isPilot
              ? "/benchmarks/ 31K CompactPilot set"
              : rep.dataset?.id === "hologram-31016"
                ? "/benchmarks/ official set"
                : "/benchmarks/ 31K set",
            href: isPilot ? "../benchmarks/#tab=scalar" : "../benchmarks/",
          };
        }
      }

      return null;
    }

    function computeFleetStanding(userNs, entries) {
      const u2 = roundNs2(userNs);
      const faster = entries.filter((e) => roundNs2(e.ns) < u2);
      const tied = entries.filter((e) => roundNs2(e.ns) === u2);
      const slower = entries.filter((e) => roundNs2(e.ns) > u2);
      const position = faster.length + 1;
      const isTied = tied.length > 0;
      const total = isTied ? entries.length : entries.length + 1;
      const tiedShortNames = [...new Set(tied.map((t) => t.shortLabel))];
      return {
        u2,
        position,
        total,
        isTied,
        isPodium: position <= 3,
        tiedDisplay: tiedShortNames.join(" & "),
        beatenCount: slower.length,
        fleetCount: entries.length,
        aheadPeer: faster.length > 0 ? faster[faster.length - 1] : null,
        behindPeer: slower.length > 0 ? slower[0] : null,
      };
    }

    function renderFleetDotStripHtml(rep = state.report) {
      if (!officialBenchmarks) {
        ensureOfficialBenchmarksLoaded(rep);
        return "";
      }
      const cohort = resolveOfficialFleetCohort(rep);
      if (!cohort || cohort.entries.length === 0) return "";
      const st = computeFleetStanding(cohort.userNs, cohort.entries);
      const tone = st.isPodium ? "podium" : st.isTied ? "tie" : "standard";
      const badgeToneCls =
        tone === "podium"
          ? " ph-bench-fleet-badge-podium"
          : tone === "tie"
            ? " ph-bench-fleet-badge-tie"
            : "";
      const pinToneCls =
        tone === "podium"
          ? " ph-bench-fleet-pin-podium"
          : tone === "tie"
            ? " ph-bench-fleet-pin-tie"
            : "";
      const icon = st.isPodium ? "♛" : st.isTied ? "◎" : "✦";
      const rankHeadline = st.isTied
        ? `Comes in tied at #${st.position}`
        : st.position === 1
          ? "Comes in at #1!"
          : `Comes in at #${st.position}`;

      let contextHtml;
      if (st.isTied) {
        const beatPart =
          st.beatenCount > 0 ? ` · beats ${st.beatenCount}/${st.fleetCount}` : "";
        contextHtml = `of ${st.total} · tied with <strong>${escapeHtml(
          st.tiedDisplay
        )}</strong> (${st.u2.toFixed(2)} ns)${beatPart}`;
      } else if (st.position === 1) {
        contextHtml = `of ${st.total} · ahead of <strong>${escapeHtml(
          cohort.entries[0].shortLabel
        )}</strong> (${cohort.entries[0].ns.toFixed(2)} ns)`;
      } else if (st.behindPeer) {
        contextHtml = `of ${st.total} · ahead of <strong>${escapeHtml(
          st.behindPeer.shortLabel
        )}</strong> (${st.behindPeer.ns.toFixed(2)} ns) · beats ${st.beatenCount}/${st.fleetCount}`;
      } else {
        const tail = cohort.entries[cohort.entries.length - 1];
        contextHtml = `of ${st.total} · right behind <strong>${escapeHtml(
          tail.shortLabel
        )}</strong> (${tail.ns.toFixed(2)} ns)`;
      }

      const minFleetNs = cohort.entries[0].ns;
      const maxFleetNs = cohort.entries[cohort.entries.length - 1].ns;
      const domainMin = Math.max(0.05, Math.min(minFleetNs, cohort.userNs));
      const domainMax = Math.max(domainMin * 1.05, Math.max(maxFleetNs, cohort.userNs));
      const logLo = Math.log(domainMin);
      const logSpan = Math.max(1e-6, Math.log(domainMax) - logLo);
      const pctForNs = (ns) => {
        const clamped = Math.max(domainMin, Math.min(domainMax, ns));
        return 3 + ((Math.log(clamped) - logLo) / logSpan) * 94;
      };

      const dotsHtml = cohort.entries
        .map((entry) => {
          const entryR2 = roundNs2(entry.ns);
          const isTiedDot = entryR2 === st.u2;
          const fleetRank =
            cohort.entries.filter((e) => roundNs2(e.ns) < entryR2).length + 1;
          const pct = pctForNs(entry.ns).toFixed(2);
          const tip = `Official #${fleetRank}/${cohort.entries.length} — ${entry.fullLabel}: ${entry.ns.toFixed(2)} ns/key (${entry.ns.toFixed(3)} ns)`;
          return `<span class="ph-bench-fleet-dot${
            isTiedDot ? " ph-bench-fleet-dot-tie" : ""
          }" style="left:${pct}%" title="${escapeHtml(tip)}"></span>`;
        })
        .join("");

      const userPct = pctForNs(cohort.userNs).toFixed(2);
      const rankSummary = `ranked #${st.position} of ${st.total}${
        st.isTied ? " (tied)" : ""
      }`;
      const userPinTip = `Your run (${cohort.winner.shortLabel}): ${cohort.userNs.toFixed(
        2
      )} ns/key — ${rankSummary}`;
      const trackAria = `Official ${cohort.cohortLabel} from ${domainMin.toFixed(
        2
      )} to ${domainMax.toFixed(2)} ns/key; your run at ${cohort.userNs.toFixed(
        2
      )} ns/key, ${rankSummary}`;

      return `
        <div class="ph-bench-fleet-strip" id="phb-fleet-strip">
          <div class="ph-bench-fleet-top">
            <div class="ph-bench-fleet-summary">
              <span class="ph-bench-fleet-badge${badgeToneCls}">
                <span aria-hidden="true">${icon}</span>
                <span>${escapeHtml(rankHeadline)}</span>
              </span>
              <span class="ph-bench-fleet-context">${contextHtml}</span>
            </div>
            <a class="ph-bench-fleet-link" href="${escapeHtml(
              cohort.href
            )}">${escapeHtml(cohort.cohortLabel)} ↗</a>
          </div>
          <div class="ph-bench-fleet-track-row">
            <span class="ph-bench-fleet-bound">${domainMin.toFixed(2)}ns</span>
            <div class="ph-bench-fleet-track" role="img" aria-label="${escapeHtml(
              trackAria
            )}">
              ${dotsHtml}
              <span class="ph-bench-fleet-pin${pinToneCls}" style="left:${userPct}%" title="${escapeHtml(
        userPinTip
      )}"></span>
            </div>
            <span class="ph-bench-fleet-bound">${domainMax.toFixed(2)}ns</span>
          </div>
        </div>
      `;
    }

    function updateFleetStripDom() {
      const slot = host.querySelector("#phb-fleet-slot");
      if (slot && state.report) {
        const resEl = host.querySelector("#phb-results");
        const scrolledPastResultsTop =
          resEl &&
          typeof resEl.getBoundingClientRect === "function" &&
          resEl.getBoundingClientRect().top < stickyViewportTopOffset() - 8;
        const anchor = scrolledPastResultsTop ? captureBelowOutputAnchor() : null;
        slot.innerHTML = renderFleetDotStripHtml(state.report);
        if (anchor) {
          restoreBelowOutputAnchor(anchor);
        }
      }
    }

    setupWorker();
    callWorker("init", initUrls)
      .then((info) => {
        state.workerReady = true;
        state.simdSupported = Boolean(info.simd128Supported);
        state.hasAotFixtures = Boolean(info.hasAotFixtures);
        if (redirectedRun) {
          const { report, sweep } = redirectedRun;
          state.report = report;
          state.sweepChmTables = sweep;
          state.suiteMode = report.suiteMode || "tier_matrix";
          state.datasetId = report.dataset.id;
          state.layoutId = state.codeLayoutId = report.configuration.layoutId;
          state.hashFunctionId = state.codeHashId = report.configuration.hashFunctionId;
          state.presetId = report.configuration.presetId;
          state.maxSolveAttempts = report.configuration.maxSolveAttempts;
          state.solveCapEditedByUser = Boolean(redirectedRun.solveCapEditedByUser);
          state.reportControlSnapshot = captureControlSnapshot();
          syncUrlQuery();
        }
        render();
        if (redirectedRun) {
          openSubmission(redirectedRun);
          const { phDemoFlow, ...rest } = history.state || {};
          history.replaceState(rest, "");
          try { sessionStorage.removeItem(pendingKey); } catch { /* Storage disabled. */ }
        }
      })
      .catch((err) => {
        if (redirectedRun) return offerRestore(host);
        state.error = `WASM initialization error: ${err.message}`;
        render();
      });

    function syncUrlQuery() {
      const next = new URL(window.location.href);
      function setIfChanged(key, value, implied = null) {
        if (value === implied) next.searchParams.delete(key);
        else next.searchParams.set(key, value);
      }
      next.searchParams.set("dataset", state.datasetId);
      // Dataset ID captures both the key count and the key distribution.
      next.searchParams.delete("keys");
      next.searchParams.set(
        "hash",
        HASH_CATALOG.find((h) => h.id === state.hashFunctionId)?.name || "XorShiftMultiplyRX"
      );
      next.searchParams.set("layout", state.layoutId);
      next.searchParams.set("preset", state.presetId);
      next.searchParams.set("suite", state.suiteMode);
      setIfChanged("attempts", state.solveCapEditedByUser ? state.maxSolveAttempts : null);
      setIfChanged("contract", state.contractMode, "both");
      setIfChanged("metric", state.chartMetric, "throughput");
      setIfChanged("codeHash", state.codeHashId, state.hashFunctionId);
      setIfChanged("codeLayout", state.codeLayoutId, state.layoutId);
      setIfChanged("codeView", state.rawdogView, "c_equiv");
      next.searchParams.set("tier", state.codeTierId);
      // Share only a manually supplied label, never a detected device model.
      if (state.deviceEditedByUser) next.searchParams.set("device", state.deviceName);
      if (next.href !== window.location.href) {
        window.history.replaceState(window.history.state, "", next);
      }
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
          pinnedBankOverridesByLayout: ds.pinnedBankOverridesByLayout || {},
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
        pinnedClassicSeeds: ds.pinnedClassicSeeds || {},
        pinnedSeedsByLayout: ds.pinnedSeedsByLayout || {},
        pinnedBankOverridesByLayout: ds.pinnedBankOverridesByLayout || {},
        hashFunctionId: effectiveHashId,
        layoutId: state.layoutId,
        presetId: state.presetId,
        maxSolveAttempts: state.maxSolveAttempts,
        mode: state.contractMode,
      };
    }

    const COMPACT_LAYOUT_MAX_WIDTH = 1259;
    const compactMql =
      typeof window.matchMedia === "function"
        ? window.matchMedia(`(max-width: ${COMPACT_LAYOUT_MAX_WIDTH}px)`)
        : null;
    let userScrolledDuringRun = false;
    let cancelRequested = false;
    let lastAutoScrollAt = 0;
    let lastProgressHeight = 0;

    function isCompactLayout() {
      if (compactMql) {
        return Boolean(compactMql.matches);
      }
      const vw = window.innerWidth || document.documentElement?.clientWidth || 0;
      return vw > 0 && vw <= COMPACT_LAYOUT_MAX_WIDTH;
    }

    function viewportBounds() {
      const vv = window.visualViewport;
      if (vv && Number.isFinite(vv.height) && vv.height > 0) {
        const top = Number.isFinite(vv.offsetTop) ? vv.offsetTop : 0;
        return { top, bottom: top + vv.height, height: vv.height };
      }
      const h = window.innerHeight || document.documentElement?.clientHeight || 0;
      return { top: 0, bottom: h, height: h };
    }

    function preferredScrollBehavior() {
      if (document.documentElement?.classList?.contains("ph-calm")) {
        return "instant";
      }
      if (
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches
      ) {
        return "instant";
      }
      return "smooth";
    }

    function performAutoScroll(topDelta, forceBehavior = null) {
      if (typeof window.scrollBy !== "function" || !topDelta) return;
      lastAutoScrollAt = Date.now();
      window.scrollBy({
        top: Math.round(topDelta),
        behavior: forceBehavior || preferredScrollBehavior(),
      });
    }

    function markUserScrollIntent() {
      if (state.running) {
        userScrolledDuringRun = true;
      }
    }

    if (typeof window.addEventListener === "function") {
      window.addEventListener("wheel", markUserScrollIntent, { passive: true });
      window.addEventListener("touchmove", markUserScrollIntent, { passive: true });
      window.addEventListener("keydown", (ev) => {
        if (!state.running || !ev) return;
        const tag =
          ev.target && ev.target.tagName ? String(ev.target.tagName).toUpperCase() : "";
        if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
        if (
          ev.key === " " &&
          (tag === "BUTTON" ||
            tag === "A" ||
            tag === "SUMMARY" ||
            (ev.target &&
              typeof ev.target.closest === "function" &&
              ev.target.closest('button, a, summary, [role="button"]')))
        ) {
          return;
        }
        if (
          ["PageDown", "PageUp", "ArrowDown", "ArrowUp", "Home", "End", " "].includes(
            ev.key
          )
        ) {
          userScrolledDuringRun = true;
        }
      });
      window.addEventListener(
        "scroll",
        () => {
          if (!state.running || userScrolledDuringRun) return;
          if (Date.now() - lastAutoScrollAt < 900) return;
          const progEl = host.querySelector("#phb-progress");
          if (!progEl || typeof progEl.getBoundingClientRect !== "function") return;
          const vp = viewportBounds();
          const rect = progEl.getBoundingClientRect();
          if (rect.bottom < vp.top || (vp.height > 0 && rect.top > vp.bottom)) {
            userScrolledDuringRun = true;
          }
        },
        { passive: true }
      );
    }

    function syncRunOutputDomOrder() {
      const outEl = host.querySelector("#phb-run-output");
      const specEl = host.querySelector("#phb-spec-pane");
      if (!outEl || !specEl || !specEl.parentNode) return;
      const active = document.activeElement;
      const preserveFocus =
        active && typeof host.contains === "function" && host.contains(active)
          ? active
          : null;
      if (isCompactLayout()) {
        if (outEl.nextElementSibling !== specEl) {
          specEl.parentNode.insertBefore(outEl, specEl);
        }
      } else if (specEl.nextElementSibling !== outEl) {
        specEl.parentNode.insertBefore(outEl, specEl.nextElementSibling);
      }
      if (
        preserveFocus &&
        document.activeElement !== preserveFocus &&
        typeof preserveFocus.focus === "function"
      ) {
        preserveFocus.focus({ preventScroll: true });
      }
    }

    if (compactMql && typeof compactMql.addEventListener === "function") {
      compactMql.addEventListener("change", syncRunOutputDomOrder);
    }

    function stickyViewportTopOffset() {
      const vp = viewportBounds();
      const hdr =
        typeof document.getElementById === "function"
          ? document.getElementById("quarto-header")
          : null;
      if (!hdr || typeof hdr.getBoundingClientRect !== "function") {
        return Math.ceil(vp.top + 16);
      }
      const nav =
        typeof hdr.querySelector === "function"
          ? hdr.querySelector(".navbar")
          : null;
      const bottom = Math.max(
        hdr.getBoundingClientRect().bottom,
        nav && typeof nav.getBoundingClientRect === "function"
          ? nav.getBoundingClientRect().bottom
          : 0
      );
      if (bottom > vp.top && (!vp.height || bottom - vp.top < vp.height * 0.35)) {
        return Math.ceil(bottom + 16);
      }
      return Math.ceil(vp.top + 16);
    }

    function revealProgressIfClipped({ checkAboveTop = false } = {}) {
      const progEl = host.querySelector("#phb-progress");
      if (!progEl || typeof progEl.getBoundingClientRect !== "function") return;
      if (typeof window.scrollBy !== "function") return;
      const vp = viewportBounds();
      if (!vp.height) return;
      const topSafe = stickyViewportTopOffset();
      const progRect = progEl.getBoundingClientRect();
      lastProgressHeight = Math.max(lastProgressHeight, progRect.height || 0);
      const bottomMargin = isCompactLayout() ? 48 : 24;
      if (progRect.bottom > vp.bottom - 16) {
        let delta = progRect.bottom - (vp.bottom - bottomMargin);
        const actionsEl = host.querySelector(".ph-bench-left-actions");
        if (actionsEl && typeof actionsEl.getBoundingClientRect === "function") {
          const maxKeepActions = actionsEl.getBoundingClientRect().top - topSafe;
          if (maxKeepActions > 0 && progRect.bottom - maxKeepActions <= vp.bottom - 16) {
            delta = Math.min(delta, maxKeepActions);
          }
        }
        if (delta > 4) {
          performAutoScroll(delta);
        }
      } else if (checkAboveTop && progRect.top < topSafe) {
        performAutoScroll(progRect.top - topSafe);
      }
    }

    function revealProgressOnStart() {
      lastProgressHeight = 0;
      revealProgressIfClipped({ checkAboveTop: true });
    }

    function captureBelowOutputAnchor() {
      if (!isCompactLayout()) return null;
      const vp = viewportBounds();
      if (!vp.height) return null;
      const topSafe = stickyViewportTopOffset();
      const progEl = host.querySelector("#phb-progress");
      if (
        progEl &&
        typeof progEl.getBoundingClientRect === "function" &&
        progEl.getBoundingClientRect().bottom > topSafe
      ) {
        return null;
      }
      const matrixWrap = host.querySelector(".ph-bench-spec-matrix-wrap");
      const codePre = host.querySelector(".ph-bench-code-pre");
      const scrollLefts = {
        matrix: matrixWrap ? matrixWrap.scrollLeft || 0 : 0,
        code: codePre ? codePre.scrollLeft || 0 : 0,
      };
      for (const sel of ["#phb-spec-pane", "#phb-code-explorer"]) {
        const el = host.querySelector(sel);
        if (!el || typeof el.getBoundingClientRect !== "function") continue;
        const rect = el.getBoundingClientRect();
        if (rect.bottom > vp.top && rect.top < vp.bottom) {
          return { selector: sel, top: rect.top, scrollLefts };
        }
      }
      return null;
    }

    function restoreBelowOutputAnchor(anchor) {
      if (!anchor) return;
      if (anchor.scrollLefts) {
        const matrixWrap = host.querySelector(".ph-bench-spec-matrix-wrap");
        if (matrixWrap && anchor.scrollLefts.matrix > 0) {
          matrixWrap.scrollLeft = anchor.scrollLefts.matrix;
        }
        const codePre = host.querySelector(".ph-bench-code-pre");
        if (codePre && anchor.scrollLefts.code > 0) {
          codePre.scrollLeft = anchor.scrollLefts.code;
        }
      }
      if (typeof window.scrollBy !== "function") return;
      const el = host.querySelector(anchor.selector);
      if (!el || typeof el.getBoundingClientRect !== "function") return;
      const shift = el.getBoundingClientRect().top - anchor.top;
      if (Math.abs(shift) > 1) {
        performAutoScroll(shift, "instant");
      }
    }

    function revealRunOutcome() {
      const resultsEl = host.querySelector("#phb-results");
      const errorEl = host.querySelector("#phb-error");
      const target = resultsEl || errorEl;
      if (!target || typeof target.getBoundingClientRect !== "function") return;
      if (typeof window.scrollBy !== "function") return;
      const vp = viewportBounds();
      if (!vp.height) return;
      const topSafe = stickyViewportTopOffset();
      const rect = target.getBoundingClientRect();
      if (isCompactLayout() && resultsEl) {
        const delta = rect.top - topSafe;
        if (Math.abs(delta) > 16) {
          performAutoScroll(delta);
        }
        return;
      }
      const previewHeight = resultsEl ? 340 : rect.height || 120;
      const previewBottom = Math.min(rect.bottom, rect.top + previewHeight);
      if (rect.top < topSafe) {
        performAutoScroll(rect.top - topSafe);
      } else if (previewBottom > vp.bottom - 20) {
        const delta = Math.min(rect.top - topSafe, previewBottom - (vp.bottom - 24));
        if (delta > 8) {
          performAutoScroll(delta);
        }
      }
    }

    function captureControlSnapshot() {
      const dsInfo = resolveActiveDatasetInfo();
      const layoutLocked =
        dsInfo.pilotOnly ||
        (state.datasetId === "custom" &&
          state.customUpload?.kind === "bundle" &&
          state.suiteMode === "tier_matrix");
      const hashLocked =
        state.suiteMode === "hash_sweep" ||
        dsInfo.pilotOnly ||
        (state.datasetId === "custom" && state.customUpload?.kind === "bundle");
      return JSON.stringify({
        suiteMode: state.suiteMode,
        datasetId: state.datasetId,
        uploadRevision: state.datasetId === "custom" ? state.uploadRevision : 0,
        layoutId: layoutLocked ? null : state.layoutId,
        hashFunctionId: hashLocked ? null : Number(state.hashFunctionId),
        maxSolveAttempts: layoutLocked ? null : Number(state.maxSolveAttempts),
        presetId: state.presetId,
        contractMode: state.contractMode,
      });
    }

    function isReportStale(rep = state.report) {
      if (!rep || !state.reportControlSnapshot) return false;
      return captureControlSnapshot() !== state.reportControlSnapshot;
    }

    function updateResultsStaleDom() {
      const staleEl = host.querySelector("[data-phb-results-stale]");
      if (staleEl) {
        staleEl.hidden = !isReportStale();
      }
    }

    function needsLocalFile() {
      return state.datasetId === "custom" && !state.customUpload;
    }

    async function handleRun() {
      if (state.running || state.uploadingFile || needsLocalFile()) return;
      if (state.suiteMode === "hash_sweep" && sweepUnavailableReason()) {
        state.suiteMode = "tier_matrix";
      }
      state.running = true;
      userScrolledDuringRun = false;
      cancelRequested = false;
      const activeRunUploadRevision = state.uploadRevision;
      state.progress = {
        phase: "start",
        percent: 2,
        detail: "Starting Web Worker...",
      };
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
      const activeRunSnapshot = captureControlSnapshot();
      state.reportControlSnapshot = "";
      syncUrlQuery();
      render();
      revealProgressOnStart();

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
          const fixedSeedSweepItems = [];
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
            if (subReport.configuration?.usedFixedSeed) {
              fixedSeedSweepItems.push({
                hashId: h.id,
                hashName: h.name,
                solvePolicy: subReport.configuration.solvePolicy || null,
                resized2x: Boolean(subReport.chmTable?.resized2x),
                bank1Elements: subReport.chmTable?.bank1Elements || 0,
                bank2Elements: subReport.chmTable?.bank2Elements || 0,
              });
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
                usedFixedSeed: Boolean(subReport.configuration?.usedFixedSeed),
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
            if (r.latency && jsMapRow?.latency) {
              r.latency.speedupVsJsMap = Number(
                (
                  jsMapRow.latency.medianNsPerLookup /
                  r.latency.medianNsPerLookup
                ).toFixed(2)
              );
            }
          }
          let sweepSkipNote = baseReport.configuration.chmSkippedReason || null;
          if (budgetExhaustedHashes.length > 0 || otherSkippedHashes.length > 0) {
            const parts = [];
            if (budgetExhaustedHashes.length > 0) {
              parts.push(
                `Exhausted fixed-size solve budget (${state.maxSolveAttempts.toLocaleString()} attempts) on ${budgetExhaustedHashes.join(
                  ", "
                )}. Try increasing the solve budget or switching the graph layout.`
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
            fixedSeedSweepItems,
            configuration: {
              ...baseReport.configuration,
              usedFixedSeed: fixedSeedSweepItems.length > 0,
              chmSkippedReason: sweepSkipNote,
            },
            results: combined,
          };
        }
      } catch (err) {
        state.error = err && err.message ? err.message : String(err);
      } finally {
        const wasCancelled =
          cancelRequested || Boolean(state.error && /cancelled/i.test(state.error));
        const belowAnchor =
          !wasCancelled && userScrolledDuringRun ? captureBelowOutputAnchor() : null;
        state.running = false;
        state.progress = null;
        if (state.report) {
          state.reportControlSnapshot = activeRunSnapshot;
          state.reportUploadRevision = activeRunUploadRevision;
        }
        syncUrlQuery();
        render();
        if (belowAnchor) {
          restoreBelowOutputAnchor(belowAnchor);
        } else if (!wasCancelled && !userScrolledDuringRun) {
          revealRunOutcome();
        }
      }
    }

    function handleCancel() {
      cancelRequested = true;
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
      if (!file || state.running || state.uploadingFile) return;
      state.uploadingFile = true;
      try {
        const buf = await file.arrayBuffer();
        if (state.running) return;
        const parsed = parseKeysOrBundle(buf, { fileName: file.name });
        state.customUpload = parsed;
        state.uploadRevision += 1;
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
        syncUrlQuery();
        state.toast = `Loaded ${file.name} (${parsed.count.toLocaleString()} × ${parsed.keyBits}-bit keys)`;
      } catch (err) {
        state.error = `File load error: ${err.message}`;
      } finally {
        state.uploadingFile = false;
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

    function submissionData(report) {
      const { id } = report.dataset;
      const { presetId, layoutId } = report.configuration;
      if (!["hologram-31016", "mshtml-37209"].includes(id) ||
          !["standard", "thorough"].includes(presetId) || !report.chmTable ||
          !report.results.some((row) => row.throughput && row.family === "perfecthash_chm") ||
          !report.results.some((row) => row.latency && row.id === "baseline_wasm_bsearch") ||
          (report.suiteMode === "hash_sweep" && Object.keys(state.sweepChmTables).length !== 6)) {
        throw new Error("Use HologramWorld or mshtml, Standard or Thorough, and Throughput + Latency. " +
          "The run must solve the selected hash or all six hashes in a sweep.");
      }
      const compact = ({ hashName, bank1Elements, bank2Elements, seeds }) => ({
        hashFunctionId: sdk.HASH_ID_BY_NAME[hashName],
        layoutFlags: LAYOUT_CATALOG[layoutId].flags,
        bank1Elements, bank2Elements, seeds,
      });
      const sweep = report.suiteMode === "hash_sweep"
        ? Object.values(state.sweepChmTables).map(compact) : [];
      // Use the community validator's names for these two SDK tiers.
      const leaderboard = {
        ...report,
        results: report.results.map((row) => {
          if (row.tierCode === "Generic_WASM_Table") return { ...row, tierCode: "Generic_WASM_Chm01" };
          if (row.tierCode === "AOT_C_WASM_O3") return { ...row, tierCode: "AOT_WASM_SIMD128" };
          return row;
        }),
      };
      const best = report.results.filter((row) => row.sweepHashId && row.throughput)
        .sort((a, b) => a.throughput.medianNsPerKey - b.throughput.medianNsPerKey)[0];
      return {
        dataset: { id },
        configuration: { presetId, layoutId },
        chmTable: compact(sweep.length && best ? state.sweepChmTables[best.sweepHashId] : report.chmTable),
        ...(sweep.length ? { sweepTables: sweep } : {}),
        perfecthashCommit: submitConfig.perfecthashCommit,
        benchmarkStartedAfterChallenge: false,
        // The server sets the first four columns. The remaining canonical
        // tier names and numeric fields contain no quotes or separators.
        results: formatLeaderboardCsv(leaderboard).trim().split("\n").slice(1)
          .map((line) => line.split(",").slice(4)),
      };
    }

    function openSubmission(saved = null) {
      const { enabled, workerOrigin, turnstileSiteKey, benchmarksRepoUrl } = submitConfig;
      const dialog = document.createElement("dialog");
      dialog.className = "ph-bench-submit";
      dialog.setAttribute("aria-labelledby", "phb-submit-title");
      dialog.innerHTML = `
        <header>
          <div>
            <p class="ph-bench-eyebrow">Community benchmarks</p>
            <h2 id="phb-submit-title" class="ph-bench-title">Submit Results</h2>
          </div>
          <form method="dialog"><button class="ph-bench-secondary-btn">Close</button></form>
        </header>
        <div role="alert" id="phb-submit-error" hidden></div>
        <section hidden>
          <p id="phb-run-summary"></p>
          <div class="ph-bench-field">
            <label for="phb-model">Device or chip</label>
            <select id="phb-model" aria-describedby="phb-hints"></select>
            <input type="text" id="phb-other" autocomplete="off" maxlength="48"
              placeholder="Model only, e.g. Ryzen 9 9950X" aria-label="Other device model" hidden>
            <small id="phb-hints"></small>
          </div>
          <div class="ph-bench-preview">
            <strong>Public files</strong>
            <p id="phb-identity"></p>
            <div id="phb-files"></div>
          </div>
          <p id="phb-notice"></p>
          <div id="phb-human"></div>
          <div role="alert" id="phb-verification-error" hidden></div>
          <button class="ph-bench-secondary-btn" id="phb-retry" hidden>Retry verification</button>
          <p role="status"></p>
          <footer>
            <button class="ph-bench-run-btn" id="phb-publish" disabled></button>
            <a target="_blank" rel="noopener noreferrer" id="phb-repo">Open GitHub</a>
            <a target="_blank" rel="noopener noreferrer" id="phb-pr" hidden>View pull request ↗</a>
          </footer>
        </section>`;
      host.querySelector(".ph-bench-host").append(dialog);
      const find = (selector) => dialog.querySelector(selector);
      const alert = find("#phb-submit-error");
      const verificationError = find("#phb-verification-error");
      const retry = find("#phb-retry");
      const status = find('[role="status"]');
      const model = find("#phb-model");
      const other = find("#phb-other");
      const publish = find("#phb-publish");
      const pr = find("#phb-pr");
      const controller = new AbortController();
      const { signal } = controller;
      let token = "";
      let widget;
      let popup;
      let popupCheck;
      let redirect = envInfo.isMobile || envInfo.isIPad || envInfo.isAndroidTablet;
      let user;
      let busy = enabled;
      let files;
      let data;
      let base;
      function showError(message) {
        alert.textContent = message;
        alert.hidden = !message;
      }
      function clearPopup() {
        clearInterval(popupCheck);
        popup?.close();
        popup = null;
        try { sessionStorage.removeItem(pendingKey); } catch { /* Storage disabled. */ }
      }
      function removeTurnstile() {
        if (widget != null) {
          window.turnstile.remove(widget);
          widget = null;
        }
      }
      dialog.addEventListener("close", () => {
        controller.abort();
        clearPopup();
        removeTurnstile();
        dialog.remove();
      });
      dialog.showModal();
      try {
        base = submissionData(state.report);
      } catch (error) {
        showError(error.message);
        return;
      }
      const device = {
        category: envInfo.isIPad || envInfo.isAndroidTablet ? "tablet" :
          envInfo.isMobile ? "mobile" : "desktop",
        os: envInfo.os,
        browserEngine: envInfo.browserEngine,
        hardwareConcurrency: envInfo.cores,
        simd128: state.report.configuration.simd128Supported,
        crossOriginIsolated: envInfo.crossOriginIsolated,
        screenLogical: `${screen.width}x${screen.height}`,
        devicePixelRatio: window.devicePixelRatio,
        webglRendererHint: rendererHint(),
        uaPlatformHint: envInfo.os,
        uaModelHint: null,
      };
      populateModels(model, device, localModel);
      if (saved) {
        const present = Array.from(model.options).some((option) => option.value === saved.model);
        model.value = present ? saved.model : "other";
        other.value = present ? saved.other : saved.model;
      }
      find("section").hidden = false;
      find("#phb-hints").textContent =
        `Suggestions use browser hints (${[device.os, device.webglRendererHint,
          device.hardwareConcurrency && device.hardwareConcurrency + " cores",
          device.devicePixelRatio + "×"].filter(Boolean).join(" · ")}). Omit names and serial numbers.`;
      find("#phb-run-summary").textContent =
        `${base.dataset.id} · ${base.configuration.presetId} · ${base.results.length} measurements`;
      find("#phb-notice").textContent = enabled
        ? "GitHub sign-in checks your public profile only. Submitting opens or updates a public " +
          "pull request for this device. Sending the same configuration again today replaces " +
          "its pending results. Accounts must be at least 14 days old."
        : "Download a submission bundle or open GitHub. To submit directly, run the benchmark " +
          "at https://perfecthash.trent.me/demo/. Your results stay on this device.";
      find("#phb-repo").href = benchmarksRepoUrl;
      const previews = {};
      for (const name of ["submission.json", "wasm_environment.json", "results.csv"]) {
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = name;
        previews[name] = document.createElement("pre");
        previews[name].tabIndex = 0;
        details.append(summary, previews[name]);
        find("#phb-files").append(details);
      }

      function updateControls() {
        publish.textContent = !enabled ? "Download submission bundle" :
          user ? "Submit to GitHub" : "Sign in with GitHub";
        publish.disabled = busy || !files || (enabled && !token);
        model.disabled = other.disabled = busy;
      }

      function preview() {
        other.hidden = model.value !== "other";
        files = null;
        const display = other.hidden ? model.value : other.value;
        const valid = /^[A-Za-z0-9 ._()+-]{2,48}$/.test(display) && display === display.trim();
        data = {
          ...base,
          device: { ...device, display },
          submittedUtc: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
        };
        if (!model.value) {
          find("#phb-identity").textContent = "Choose a device to preview the files.";
          find("#phb-files").hidden = true;
          updateControls();
          return;
        }
        find("#phb-identity").textContent = user
          ? `Signed in as ${user.login}. Verification flags apply only if the server accepts this run.`
          : "Draft preview. GitHub identity and verification status are placeholders.";
        showError("");
        if (valid) {
          try {
            files = window.phDemoFiles(data, user || null, navigator.userAgent);
          } catch {
            showError("Check the device model. Models must be free of personal data and " +
              "timings must meet the benchmark limits.");
          }
        } else {
          showError("Use 2–48 letters, digits, spaces or . _ ( ) + - for the model.");
        }
        for (const [name, pre] of Object.entries(previews)) {
          pre.textContent = files?.[name] || "";
        }
        find("#phb-files").hidden = !files;
        updateControls();
      }

      function fail(error) {
        if (signal.aborted) return;
        busy = false;
        status.textContent = "";
        showError(error.message || "Submission failed. Please try again.");
        updateControls();
      }

      async function api(endpoint, body) {
        const headers = {};
        if (sessionToken) headers.Authorization = `Bearer ${sessionToken}`;
        if (body) headers["Content-Type"] = "application/json";
        const response = await fetch(workerOrigin + "/api/v1/" + endpoint, {
          method: body ? "POST" : "GET",
          credentials: "include", redirect: "error", cache: "no-store",
          headers, signal: endpoint === "submit" ? undefined : signal,
          body: body && JSON.stringify(body),
        });
        const result = await response.json().catch(() => null);
        if (response.status === 401) {
          sessionToken = "";
          user = null;
          preview();
          throw new Error("Your GitHub session expired. Sign in again.");
        }
        if (response.status === 409 && result?.error === "run_conflict") {
          throw new Error("A different run already uses this device, system, browser and revision " +
            "today. To protect that run, submit a different dataset, layout, hash, preset or " +
            "set of measurements on another UTC day.");
        }
        if (!response.ok || !result) {
          throw new Error(response.status === 429
            ? "Submission limit reached. Try again later."
            : `Could not complete verification (${result?.error || response.status}). Please retry.`);
        }
        return result;
      }

      async function session(error) {
        const result = await api("session");
        user = result.authenticated ? result.githubUser : null;
        if (!user) sessionToken = "";
        busy = false;
        status.textContent = "";
        preview();
        if (error) showError(error === "account_too_new"
          ? "Your GitHub account must be at least 14 days old to submit."
          : "GitHub sign-in did not finish. Please try again.");
      }

      function signIn() {
        const flow = crypto.randomUUID().replaceAll("-", "");
        const back = new URL("/demo/", location.origin);
        back.searchParams.set("ph_flow", flow);
        if (["localhost", "127.0.0.1"].includes(location.hostname)) {
          back.searchParams.set("submitApi", workerOrigin);
        }
        const start = new URL("/api/v1/auth/github/start", workerOrigin);
        start.searchParams.set("return_to", back.href);
        let stored = false;
        try {
          sessionStorage.setItem(pendingKey, JSON.stringify({
            report: state.report, sweep: state.sweepChmTables, model: model.value,
            solveCapEditedByUser: state.solveCapEditedByUser,
            other: other.hidden ? "" : other.value, origin: workerOrigin, flow,
            commit: submitConfig.perfecthashCommit, until: Date.now() + 900000,
          }));
          stored = true;
        } catch { /* A popup can finish sign-in without session storage. */ }
        status.textContent = "Waiting for GitHub sign-in…";
        if (!redirect || !stored) {
          start.searchParams.set("mode", "popup");
          popup = window.open(start, "_blank", "popup,width=560,height=720");
          if (popup) {
            // The popup can close before its posted message is dispatched.
            // Give the message a full polling interval. If the browser
            // severs window.opener, retry in this tab on the next click.
            let sawClosed = false;
            popupCheck = setInterval(() => {
              if (!popup?.closed) return;
              if (sawClosed) {
                clearPopup();
                redirect = true;
                fail(new Error("Sign-in window closed. Try again in this tab."));
              }
              sawClosed = true;
            }, 750);
            return;
          }
        }
        if (!stored) throw new Error("Allow popups or session storage to continue.");
        start.searchParams.set("mode", "redirect");
        location.assign(start);
      }

      async function liveProof(module, keys, datasetId, challenge) {
        signal.throwIfAborted();
        const { chmTable, sweepTables } = data;
        let verifier, cancel, proof;
        try {
          verifier = new Worker(new URL("./ph-demo-submit-config.js", currentScriptUrl));
          proof = await new Promise((resolve, reject) => {
            cancel = () => reject(signal.reason);
            signal.addEventListener("abort", cancel, { once: true });
            verifier.onerror = verifier.onmessageerror = (event) => {
              event.preventDefault();
              reject(event);
            };
            verifier.onmessage = (event) => resolve(event.data);
            // Keep the canonical keys available if the worker fails to start.
            verifier.postMessage({ module, keys, datasetId, challenge, chmTable, sweepTables });
          });
        } catch {
          signal.throwIfAborted();
          return window.phDemoFallback(module, keys, datasetId, chmTable, challenge, sweepTables, signal);
        } finally {
          if (cancel) signal.removeEventListener("abort", cancel);
          verifier?.terminate();
        }
        if (proof.error) throw new Error("Unable to verify the live WASM proof.");
        return proof;
      }

      async function submit() {
        status.textContent = "Verifying the solved table and timing live lookups…";
        const datasetId = data.dataset.id;
        const dataset = BUNDLED_DATASETS.find((d) => d.id === datasetId);
        const challenge = await api("challenge", {
          datasetId, presetId: data.configuration.presetId, turnstileToken: token,
        });
        const [wasm, keys] = await Promise.all(
          [initUrls.coreWasmUrl, new URL(dataset.file, wasmBaseUrl)]
            .map(async (url) => (await fetch(url, { signal })).arrayBuffer())
        );
        const proof = await liveProof(await WebAssembly.compile(wasm), keys, datasetId, challenge);
        status.textContent = "Sending reviewed files to GitHub…";
        const bytes = new TextEncoder().encode(JSON.stringify(files));
        const digest = await crypto.subtle.digest("SHA-256", bytes);
        const previewDigest = Array.from(new Uint8Array(digest), (b) =>
          b.toString(16).padStart(2, "0")).join("");
        signal.throwIfAborted();
        const result = await api("submit", {
          ...data, previewDigest, challengeToken: challenge.challengeToken, ...proof,
        });
        const prefix = benchmarksRepoUrl + "/pull/";
        if (!result.prUrl?.startsWith(prefix) || !/^\d+$/.test(result.prUrl.slice(prefix.length))) {
          throw new Error("The server returned an unexpected pull request URL.");
        }
        verification("");
        pr.href = result.prUrl;
        pr.hidden = false;
        publish.hidden = true;
        find("#phb-human").hidden = true;
        removeTurnstile();
        status.textContent = "Verified and submitted for review.";
        pr.focus();
      }

      model.addEventListener("change", preview);
      other.addEventListener("input", preview);
      publish.addEventListener("click", async () => {
        if (busy || !files) return;
        if (!enabled) {
          downloadBlob("submission-bundle.json", "application/json", JSON.stringify(files, null, 2));
          return;
        }
        busy = true;
        const submitting = Boolean(user);
        showError("");
        updateControls();
        try {
          if (!user) {
            signIn();
            return;
          }
          if (Date.now() - Date.parse(data.submittedUtc) > 840000) {
            preview();
            throw new Error("Preview timestamp refreshed. Check the files and submit again.");
          }
          await submit();
        } catch (error) {
          fail(error);
          // Even a 401 that cleared the session may have spent the token.
          if (submitting && !signal.aborted) {
            verification("");
            window.turnstile.reset(widget);
          }
        }
      });
      preview();
      if (!enabled) return;
      window.addEventListener("message", (event) => {
        if (!popup || event.source !== popup || event.origin !== workerOrigin ||
            event.data?.type !== "ph-demo-auth-complete") return;
        clearPopup();
        sessionToken = event.data.token || "";
        session(event.data.error).catch(fail);
      }, { signal });
      status.textContent = "Checking GitHub session…";
      session(saved?.error).catch(fail);
      // Verification and the session request can finish in either order.
      // A model edit or a new preview must never erase a Turnstile error.
      function verification(value, message = "") {
        if (signal.aborted || !pr.hidden) return;
        token = value;
        verificationError.textContent = message;
        verificationError.hidden = retry.hidden = !message;
        updateControls();
      }
      async function verifyBrowser() {
        verification("");
        try {
          const turnstile = await loadTurnstile();
          if (signal.aborted || !pr.hidden) return;
          removeTurnstile();
          widget = turnstile.render(find("#phb-human"), {
            sitekey: turnstileSiteKey,
            size: "flexible",
            callback: (value) => verification(value),
            "expired-callback": () => verification("", "Turnstile verification expired."),
            "error-callback": () => {
              verification("", "Turnstile could not verify your browser.");
              return true;
            },
          });
        } catch {
          verification("", "Turnstile could not load. Check your connection and try again.");
        }
      }
      retry.addEventListener("click", verifyBrowser);
      verifyBrowser();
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
        if (!userScrolledDuringRun) {
          const progEl = host.querySelector("#phb-progress");
          const curHeight =
            progEl && typeof progEl.getBoundingClientRect === "function"
              ? progEl.getBoundingClientRect().height || 0
              : 0;
          if (curHeight > lastProgressHeight + 1) {
            revealProgressIfClipped();
          }
        }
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
              ? `${r.usedFixedSeed ? "Fixed+JIT " : "JIT "}${r.jitWarmUs.toFixed(
                  0
                )} µs (${r.jitBytes} B)`
              : r.usedFixedSeed
                ? `Fixed seed (${r.solveMs.toFixed(1)} ms)`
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

      let fixedSeedRunBanner = "";
      if (
        rep.suiteMode === "hash_sweep" &&
        Array.isArray(rep.fixedSeedSweepItems) &&
        rep.fixedSeedSweepItems.length > 0
      ) {
        const summaries = rep.fixedSeedSweepItems.map((item) => {
          const sp = item.solvePolicy;
          if (!sp) return escapeHtml(item.hashName);
          const n99Prefix = sp.isUpperBound ? ">" : "~";
          const resizeTag = item.resized2x ? ", 1-resize 2× banks" : "";
          return `<code>${escapeHtml(item.hashName)}</code> (${escapeHtml(
            sp.perTryLabel
          )}, ${n99Prefix}${sp.attemptsFor99.toLocaleString()} tries @99%${resizeTag})`;
        });
        fixedSeedRunBanner = `
          <div class="ph-bench-alert ph-bench-alert-info">
            <div><strong>Fixed seeds used (${
              rep.fixedSeedSweepItems.length
            }/6 sweep hashes):</strong> ${summaries.join(
              " · "
            )} — pre-verified fixed seeds were used where random solving within ${rep.configuration.maxSolveAttempts.toLocaleString()} attempts falls below 99% probability, keeping the sweep focused on runtime lookup latency &amp; throughput.</div>
          </div>`;
      } else if (
        rep.suiteMode !== "hash_sweep" &&
        rep.configuration.usedFixedSeed &&
        rep.configuration.solvePolicy
      ) {
        const sp = rep.configuration.solvePolicy;
        const n99Prefix = sp.isUpperBound ? ">" : "~";
        const resizeClause =
          sp.resized2x && rep.chmTable
            ? `; 0/${(
                sp.baseZeroTrials ||
                sp.observedTrials ||
                4000
              ).toLocaleString()} at initial 1× banks, 1-resize <code>${rep.chmTable.bank1Elements.toLocaleString()} + ${rep.chmTable.bank2Elements.toLocaleString()}</code> banks`
            : "";
        fixedSeedRunBanner = `
          <div class="ph-bench-alert ph-bench-alert-info">
            <div><strong>Fixed seed used (<code>${escapeHtml(
              rep.configuration.hashFunctionName
            )}</code> · <code>${escapeHtml(
              rep.configuration.layoutName
            )}</code>):</strong> Probabilistic observation gives <strong>${escapeHtml(
              sp.perTryLabel
            )}</strong> (${escapeHtml(
              sp.withinBudgetLabel
            )} chance within ${rep.configuration.maxSolveAttempts.toLocaleString()} attempts${resizeClause}), requiring <strong>${n99Prefix}${sp.attemptsFor99.toLocaleString()} attempts</strong> for a 99% solve probability — benchmarked directly from a pre-verified fixed seed.</div>
          </div>`;
      }

      const measuredChmCount = Array.isArray(rep.results)
        ? rep.results.filter((r) => r.family === "perfecthash_chm").length
        : 0;
      const hasPilotRow =
        Boolean(rep.compactPilotTable) ||
        (Array.isArray(rep.results) &&
          rep.results.some((r) => r.family === "perfecthash_pilot"));
      let provenanceScope;
      if (rep.suiteMode === "hash_sweep") {
        const sweepLayout =
          rep.configuration.layoutName || rep.configuration.layoutId;
        provenanceScope =
          measuredChmCount === 0
            ? hasPilotRow
              ? "CompactPilot + Baselines (0/6 Chm01 solved)"
              : "Baselines Only (0/6 Chm01 solved)"
            : measuredChmCount < HASH_CATALOG.length
              ? `6-Hash Sweep (${measuredChmCount}/${HASH_CATALOG.length} Chm01 · ${sweepLayout})`
              : `6-Hash Sweep (${sweepLayout})`;
      } else if (rep.chmTable && measuredChmCount > 0) {
        provenanceScope = `${
          rep.configuration.layoutName || rep.configuration.layoutId
        } · ${rep.chmTable.hashName}`;
      } else if (hasPilotRow) {
        provenanceScope = rep.configuration?.chmSkippedReason
          ? "CompactPilot + Baselines (Chm01 skipped)"
          : "CompactPilot MPHF";
      } else {
        provenanceScope = "Baselines Only (Chm01 skipped)";
      }
      const provenancePreset =
        BENCHMARK_PRESETS[rep.configuration.presetId]?.label ||
        rep.configuration.presetId ||
        "Standard";

      return `
        <div class="ph-bench-results-region" id="phb-results">
        <div class="ph-bench-results-meta">
          <span class="ph-bench-results-meta-title">
            Measured: <strong>${escapeHtml(
              rep.dataset.label || rep.dataset.id
            )}</strong> · ${escapeHtml(provenanceScope)} · ${escapeHtml(
        provenancePreset
      )}
          </span>
          <div class="ph-bench-results-meta-actions">
            <span class="ph-bench-results-stale" data-phb-results-stale ${
              isReportStale(rep) ? "" : "hidden"
            }>Controls changed — press Run to refresh</span>
            <button type="button" class="ph-bench-meta-submit-btn" data-phb-action="submit" aria-haspopup="dialog">
              Submit Results
            </button>
          </div>
        </div>
        <div class="ph-bench-fleet-slot" id="phb-fleet-slot">${renderFleetDotStripHtml(
          rep
        )}</div>
        <div class="ph-bench-kpis">
          <div class="ph-bench-kpi">
            <div class="ph-bench-kpi-label">${tipHeadingHtml(
              "kpi-fastest",
              "Fastest Lookup (Median · Best)"
            )}</div>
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
            <div class="ph-bench-kpi-label">${tipHeadingHtml(
              "kpi-speedup",
              "Speedup vs JS Map"
            )}</div>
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
            <div class="ph-bench-kpi-label">${tipHeadingHtml(
              "kpi-mphf",
              "Smallest MPHF"
            )}</div>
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
            <div class="ph-bench-kpi-label">${tipHeadingHtml(
              "kpi-jit",
              "RawDog-WASM JIT & Drift"
            )}</div>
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

        ${skippedBanner}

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

          ${fixedSeedRunBanner}

          <div class="ph-bench-table-wrap">
            <table class="ph-bench-table">
              <thead>
                <tr>
                  <th>${tipHeadingHtml("res-tier", "Tier / Engine")}</th>
                  <th>${tipHeadingHtml("res-footprint", "Table Footprint")}</th>
                  <th>${tipHeadingHtml("res-best", "Best (ns/key)")}</th>
                  <th>${tipHeadingHtml("res-median", "Median (ns/key)")}</th>
                  <th>${tipHeadingHtml("res-iqr", "IQR (Q1–Q3)")}</th>
                  <th>${tipHeadingHtml("res-mkeys", "Mkeys/s (Med / Peak)")}</th>
                  <th>${tipHeadingHtml("res-latency", "Latency Med / Best (ns)")}</th>
                  <th>${tipHeadingHtml("res-vsmap", "vs JS Map")}</th>
                  <th>${tipHeadingHtml("res-compile", "Compile / Solve")}</th>
                  <th>${tipHeadingHtml("res-checksum", "Checksum")}</th>
                </tr>
              </thead>
              <tbody>
                ${tableRowsHtml}
              </tbody>
            </table>
          </div>

          <div class="ph-bench-export-bar">
            <button type="button" class="ph-bench-run-btn" data-phb-action="submit" aria-haspopup="dialog">
              Submit Results
            </button>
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
        </div>
      `;
    }

    function renderRunOutputInner() {
      const progressHtml = state.running
        ? `
            <div class="ph-bench-progress-wrap" id="phb-progress" role="status" aria-live="polite">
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
        : "";
      const errorHtml = state.error
        ? `<div class="ph-bench-alert ph-bench-alert-err" id="phb-error" role="alert"><strong>Error:</strong> ${escapeHtml(
            state.error
          )}</div>`
        : "";
      const resultsHtml = renderResultsSection();
      if (!progressHtml && !errorHtml && !resultsHtml) {
        return "";
      }
      return `${progressHtml}${errorHtml}${resultsHtml}`;
    }

    function resolveActiveDatasetInfo() {
      if (state.datasetId === "custom" && state.customUpload) {
        const up = state.customUpload;
        const isPilotBundle =
          up.kind === "bundle" && up.header && up.header.algorithmId === 2;
        return {
          id: "custom",
          label: up.fileName,
          numberOfKeys: up.count || 31016,
          keyBits: up.keyBits || 32,
          pilotOnly: Boolean(isPilotBundle && up.keyBits === 64),
          downsizeFriendly: false,
          isBundleUpload: up.kind === "bundle",
          pinnedSeedsByLayout: {},
          pinnedBankOverridesByLayout: {},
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
        pilotOnly: Boolean(ds.pilotOnly),
        downsizeFriendly: Boolean(ds.downsizeFriendly),
        isBundleUpload: false,
        pinnedSeedsByLayout: ds.pinnedSeedsByLayout || {},
        pinnedBankOverridesByLayout: ds.pinnedBankOverridesByLayout || {},
        pinnedClassicSeeds: ds.pinnedClassicSeeds || {},
      };
    }

    function effectiveBudgetForRow(hashId) {
      if (
        state.suiteMode === "hash_sweep" ||
        state.solveCapEditedByUser ||
        hashId === state.hashFunctionId
      ) {
        return state.maxSolveAttempts;
      }
      return defaultMaxSolveAttemptsForHash(hashId);
    }

    function evaluateUiSolvePolicy(dsInfo, layoutId, hashId, budgetOverride = null) {
      const budget =
        budgetOverride !== null
          ? Number(budgetOverride)
          : effectiveBudgetForRow(hashId);
      return evaluateSolveBudgetPolicy({
        datasetId: dsInfo.id,
        layoutId,
        hashFunctionId: hashId,
        maxSolveAttempts: budget,
        numberOfKeys: dsInfo.numberOfKeys,
        pilotOnly: Boolean(dsInfo.pilotOnly),
        pinnedSeedsByLayout: dsInfo.pinnedSeedsByLayout,
        pinnedBankOverridesByLayout: dsInfo.pinnedBankOverridesByLayout,
        pinnedClassicSeeds: dsInfo.pinnedClassicSeeds,
      });
    }

    function getMatchingLiveReport(dsInfo) {
      const rep = state.report;
      if (!rep || !rep.dataset) return null;
      if (dsInfo.id === "custom") {
        return rep.dataset.label === dsInfo.label &&
          state.reportUploadRevision === state.uploadRevision
          ? rep
          : null;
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
      const previewPolicy = evaluateUiSolvePolicy(
        dsInfo,
        layoutMeta.id,
        hashId
      );
      const previewBanks =
        !liveChm && previewPolicy.useFixedSeed && previewPolicy.resizedBanks
          ? previewPolicy.resizedBanks
          : null;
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
        } else if (previewBanks) {
          bank1 = previewBanks[0];
          bank2 = previewBanks[1];
          totalElements = bank1 + bank2;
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
        const edges =
          previewBanks && isBipartite
            ? previewBanks[0]
            : n < 8
              ? 8
              : roundUpPow2U32(n);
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
      const usedFixedSeed = liveChm
        ? Boolean(liveChm.usedFixedSeed)
        : Boolean(previewPolicy.useFixedSeed);
      if (liveChm && Array.isArray(liveChm.seeds)) {
        seeds = liveChm.seeds.map((v) => v >>> 0);
      } else {
        const pinned =
          previewPolicy.useFixedSeed && Array.isArray(previewPolicy.pinnedSeeds)
            ? previewPolicy.pinnedSeeds
            : null;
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
        usedFixedSeed,
        resized2x: liveChm
          ? Boolean(liveChm.resized2x)
          : Boolean(previewPolicy.useFixedSeed && previewPolicy.resized2x),
        solvePolicy: previewPolicy,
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
              <span class="ph-bench-code-sublabel">${tipHeadingHtml(
                "code-view",
                "Code View"
              )}</span>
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
              <span class="ph-bench-code-sublabel">${tipHeadingHtml(
                "code-hash",
                "Hash Variant"
              )}</span>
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
              <span class="ph-bench-code-sublabel">${tipHeadingHtml(
                "code-layout",
                "Graph Layout"
              )}</span>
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
        ? tierSpec.isChm && g.usedFixedSeed
          ? `<span class="ph-bench-code-chip ph-bench-code-chip-live">Live Fixed-Seed Constants${
              g.resized2x ? " (1-Resize 2×)" : ""
            }</span>`
          : `<span class="ph-bench-code-chip ph-bench-code-chip-live">Live Solved Constants${
              tierSpec.isChm && g.solveAttempts
                ? ` (${g.solveAttempts} ${g.solveAttempts === 1 ? "try" : "tries"})`
                : ""
            }</span>`
        : tierSpec.isChm && g.usedFixedSeed
          ? `<span class="ph-bench-code-chip ph-bench-code-chip-fixed">Pinned Fixed Seed${
              g.resized2x ? " (1-Resize 2×)" : " (Verified)"
            }</span>`
          : `<span class="ph-bench-code-chip">Canonical Preview Constants</span>`;

      return `
        <div class="ph-bench-code-top">
          <div class="ph-bench-code-heading-row">
            <h3 class="ph-bench-code-title">${tipHeadingHtml(
              "code-explorer",
              "Variant Kernel Code Explorer"
            )}</h3>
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
      syncUrlQuery();
      const box = host.querySelector("#phb-code-explorer");
      if (!box) return;
      box.innerHTML = renderCodeExplorerInner();
      bindCodeExplorerListeners();
      if (document.querySelector(".ph-tip-popover")) {
        window.dispatchEvent(new Event("resize"));
      }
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

    // Ordered from fewest ALU ops (top) to strongest algebraic mixing (bottom)
    // so ~L1 Hit latency and Solve Probability form an immediate visual tradeoff.
    const HASH_SPEC_MATRIX = [
      {
        id: 2,
        name: "MultiplyShiftRX",
        pow2MathHtml: "v = (k * s) &gt;&gt; sh",
        frMathHtml: "u = k * s",
        pow2Ops: "6 ops (2 mul, 2 shr)",
        frOps: "6 ops (2 mul, 2 mulhi)",
        pow2Cyc: "~5–6 cyc",
        frCyc: "~6–7 cyc",
        pow2L1Class: "ph-heat-5",
        frL1Class: "ph-heat-5",
        pow2SimdNative: true,
        frSimdNative: true,
      },
      {
        id: 1,
        name: "MultiplyShiftR",
        pow2MathHtml: "v = ((k * s) &gt;&gt; r) &amp; M",
        frMathHtml:
          'u = rotr32(k * s, r) <span class="ph-spec-math-cmt">/* FR */</span>',
        pow2Ops: "8 ops (2 mul, 2 shr/and)",
        frOps: "8 ops (2 mul, 2 rotr)",
        pow2Cyc: "~6–7 cyc",
        frCyc: "~7–8 cyc",
        pow2L1Class: "ph-heat-5",
        frL1Class: "ph-heat-4",
        pow2SimdNative: true,
        frSimdNative: false,
      },
      {
        id: 3,
        name: "Mulshrolate2RX",
        pow2MathHtml: "v = rotr32(k * s, r) &gt;&gt; sh",
        frMathHtml: "u = rotr32(k * s, r)",
        pow2Ops: "8 ops (2 mul, 2 rotr)",
        frOps: "8 ops (2 mul, 2 rotr)",
        pow2Cyc: "~7–8 cyc",
        frCyc: "~7–8 cyc",
        pow2L1Class: "ph-heat-4",
        frL1Class: "ph-heat-4",
        pow2SimdNative: false,
        frSimdNative: false,
      },
      {
        id: 4,
        name: "Mulshrolate4RX",
        pow2MathHtml: "v = (rotr32(k * a, r) * b) &gt;&gt; sh",
        frMathHtml: "u = rotr32(k * a, r) * b",
        pow2Ops: "10 ops (4 mul, 2 rotr)",
        frOps: "10 ops (4 mul, 2 rotr)",
        pow2Cyc: "~9–10 cyc",
        frCyc: "~9–11 cyc",
        pow2L1Class: "ph-heat-2",
        frL1Class: "ph-heat-2",
        pow2SimdNative: false,
        frSimdNative: false,
      },
      {
        id: 5,
        name: "XorShiftMultiplyRX",
        pow2MathHtml: "v = ((k ^ (k &gt;&gt; r)) * s) &gt;&gt; sh",
        frMathHtml: "u = (k ^ (k &gt;&gt; r)) * s",
        pow2Ops: "10 ops (2 xor/shr, 2 mul)",
        frOps: "10 ops (2 xor, 2 mul)",
        pow2Cyc: "~7–8 cyc",
        frCyc: "~8–9 cyc",
        pow2L1Class: "ph-heat-4",
        frL1Class: "ph-heat-3",
        pow2SimdNative: true,
        frSimdNative: true,
      },
      {
        id: 6,
        name: "MultiplyXorShiftMultiplyRX",
        pow2MathHtml: "p=k*a; v=((p^(p&gt;&gt;r))*b)&gt;&gt;sh",
        frMathHtml: "p=k*a; u=(p^(p&gt;&gt;r))*b",
        pow2Ops: "12 ops (4 mul, 2 xor/shr)",
        frOps: "12 ops (4 mul, 2 xor)",
        pow2Cyc: "~10–11 cyc",
        frCyc: "~10–12 cyc",
        pow2L1Class: "ph-heat-l1-warm",
        frL1Class: "ph-heat-l1-warm",
        pow2SimdNative: true,
        frSimdNative: true,
      },
    ];

    function estimateSolveProbSpec(dsInfo, geom, hashId) {
      const policy = evaluateUiSolvePolicy(dsInfo, geom.layoutId, hashId);
      if (policy.pilotOnly) {
        return {
          label: "Pilot 64b",
          heatClass: "ph-heat-na",
          pct: null,
          policy,
        };
      }
      const pct = policy.pctPerTry;
      let heatClass;
      if (pct >= 30) {
        heatClass = "ph-heat-5";
      } else if (pct >= 18) {
        heatClass = "ph-heat-4";
      } else if (pct >= 8) {
        heatClass = "ph-heat-3";
      } else if (pct >= 1) {
        heatClass = "ph-heat-2";
      } else {
        heatClass = "ph-heat-1";
      }
      return {
        label: policy.perTryLabel,
        heatClass,
        pct,
        policy,
      };
    }

    function renderFixedSeedNoticeInner() {
      const dsInfo = resolveActiveDatasetInfo();
      if (needsLocalFile() || dsInfo.pilotOnly || dsInfo.isBundleUpload) {
        return { hidden: true, warn: false, html: "" };
      }

      if (state.suiteMode === "hash_sweep") {
        const policies = HASH_SPEC_MATRIX.map((row) => ({
          row,
          policy: evaluateUiSolvePolicy(
            dsInfo,
            state.layoutId,
            row.id,
            state.maxSolveAttempts
          ),
        }));
        const fixedItems = policies.filter((item) => item.policy.useFixedSeed);
        if (fixedItems.length === 0) {
          return { hidden: true, warn: false, html: "" };
        }
        const details = fixedItems
          .map(({ row, policy }) => {
            const pfx = policy.isUpperBound ? "&gt;" : "~";
            return `<code>${escapeHtml(row.name)}</code> (${escapeHtml(
              policy.perTryLabel
            )} &rarr; ${pfx}${policy.attemptsFor99.toLocaleString()} tries @99%)`;
          })
          .join(", ");
        return {
          hidden: false,
          warn: false,
          html: `<strong>Fixed seeds active (${
            fixedItems.length
          }/6 sweep hashes):</strong> ${details} fall below 99% solve probability within the <strong>${state.maxSolveAttempts.toLocaleString()}-attempt</strong> budget and will use pre-verified fixed seeds so all 6 hashes benchmark runtime lookup performance.`,
        };
      }

      const pol = evaluateUiSolvePolicy(
        dsInfo,
        state.layoutId,
        state.hashFunctionId,
        state.maxSolveAttempts
      );
      if (pol.useFixedSeed) {
        const n99Prefix = pol.isUpperBound ? "&gt;" : "~";
        const trialsNote = pol.observedTrials
          ? ` over ${pol.observedTrials.toLocaleString()} draws`
          : "";
        const resizeNote =
          pol.resized2x && Array.isArray(pol.resizedBanks)
            ? `; 0/${(
                pol.baseZeroTrials ||
                pol.observedTrials ||
                4000
              ).toLocaleString()} at 1&times; banks, using 1-resize <code>${pol.resizedBanks[0].toLocaleString()}+${pol.resizedBanks[1].toLocaleString()}</code>`
            : "";
        const raiseHint =
          !pol.resized2x && pol.attemptsFor99 <= 4096
            ? ` Raise <strong>Solve Budget</strong> &ge; ${pol.attemptsFor99.toLocaleString()} to solve live.`
            : "";
        return {
          hidden: false,
          warn: false,
          html: `<strong>Fixed seed active:</strong> Probabilistic observation gives <strong>${escapeHtml(
            pol.perTryLabel
          )}</strong> (<strong>${escapeHtml(
            pol.withinBudgetLabel
          )}</strong> chance in ${pol.maxSolveAttempts.toLocaleString()} tries${escapeHtml(
            trialsNote
          )}${resizeNote}), requiring <strong>${n99Prefix}${pol.attemptsFor99.toLocaleString()} attempts</strong> for 99% solve confidence — using a pre-verified fixed seed to benchmark lookup performance.${raiseHint}`,
        };
      }

      if (pol.unlikelyWithinBudget && !pol.hasPinnedSeeds) {
        return {
          hidden: false,
          warn: true,
          html: `<strong>Low solve budget note:</strong> Estimated solve rate is <strong>${escapeHtml(
            pol.perTryLabel
          )}</strong> (${escapeHtml(
            pol.withinBudgetLabel
          )} chance within ${pol.maxSolveAttempts.toLocaleString()} attempts; ~${pol.attemptsFor99.toLocaleString()} attempts for 99% confidence on custom keys). Increase <strong>Solve Budget</strong> if live solving exhausts.`,
        };
      }

      return { hidden: true, warn: false, html: "" };
    }

    function formatCompactAttempts(n, isUpperBound = false) {
      const pfx = isUpperBound ? ">" : "~";
      if (n >= 100000) {
        return `${pfx}${Math.round(n / 1000)}k`;
      }
      if (n >= 10000) {
        return `${pfx}${(n / 1000).toFixed(1).replace(/\.0$/, "")}k`;
      }
      return `${pfx}${n.toLocaleString()}`;
    }

    function updateFixedSeedNoticeDom() {
      const el = host.querySelector("#phb-seed-notice");
      if (!el) return;
      const spec = renderFixedSeedNoticeInner();
      el.hidden = spec.hidden;
      el.classList.toggle("ph-bench-seed-notice-warn", Boolean(spec.warn));
      el.innerHTML = spec.html;
    }

    function describeWorkloadHintHtml(dsInfo) {
      if (needsLocalFile()) return "Load the local file to preview its key count and layout.";
      const rawBytes = dsInfo.numberOfKeys * (dsInfo.keyBits / 8);
      if (dsInfo.id === "hologram-31016") {
        return `31,016 × <code>u32</code> (${formatBytes(
          rawBytes
        )}) · Real Windows PE symbol RVAs with dense <code>+2/+4</code> byte strides (stresses single-multiply hashes).`;
      }
      if (dsInfo.id === "mshtml-37209") {
        return `37,209 × <code>u32</code> (${formatBytes(
          rawBytes
        )}) · Crosses 32,768 threshold where Pow2 jumps <code>128 KiB u16 → 512 KiB u32</code> while FastRange stays <code>152.8 KiB u16</code>.`;
      }
      if (dsInfo.pilotOnly) {
        return `${dsInfo.numberOfKeys.toLocaleString()} × <code>u64</code> (${formatBytes(
          rawBytes
        )}) · Full-entropy 64-bit workload evaluated with <code>CompactPilot</code> (~2.55 bits/key).`;
      }
      if (dsInfo.keyBits === 64) {
        return `${dsInfo.numberOfKeys.toLocaleString()} × <code>u64</code> (${formatBytes(
          rawBytes
        )}) · Sparse 64-bit keys projected injectively to 32-bit via <code>DownsizeBitmap</code> before 2-leg hashing.`;
      }
      return `${dsInfo.numberOfKeys.toLocaleString()} × <code>u32</code> (${formatBytes(
        rawBytes
      )}) · Uniform synthetic key stream for cache-tier lookup benchmarking.`;
    }

    function renderCondensedPipelineHtml(g) {
      if (g.dsInfo.pilotOnly) {
        return [
          '<span class="ph-p-cmt">// Full-entropy 64-bit workload uses CompactPilot MPHF:</span>',
          '<span class="ph-p-var">b</span> = <span class="ph-p-fn">SkewBucket</span>(<span class="ph-p-var">Key64</span>); <span class="ph-p-var">p</span> = <span class="ph-p-fn">Pilots</span>[<span class="ph-p-var">b</span>];',
          '<span class="ph-p-kw">return</span> <span class="ph-p-fn">RemapHoles</span>(<span class="ph-p-fn">Slot</span>(<span class="ph-p-var">Key64</span>, <span class="ph-p-var">p</span>));',
        ].join("\n");
      }

      const maskHex = `0x${(g.indexMask >>> 0).toString(16).toUpperCase()}`;
      const retMask =
        g.indexMask !== 0xffffffff
          ? ` &amp; <span class="ph-p-cn">${maskHex}</span>`
          : "";

      if (g.isFastRange) {
        let leg1;
        let leg2;
        if (g.hashId === 2) {
          leg1 = `<span class="ph-p-var">u1</span>=<span class="ph-p-var">k</span>*<span class="ph-p-var">s1</span>`;
          leg2 = `<span class="ph-p-var">u2</span>=<span class="ph-p-var">k</span>*<span class="ph-p-var">s2</span>`;
        } else if (g.hashId === 1 || g.hashId === 3) {
          leg1 = `<span class="ph-p-var">u1</span>=<span class="ph-p-fn">rotr32</span>(<span class="ph-p-var">k</span>*<span class="ph-p-var">s1</span>,<span class="ph-p-var">r1</span>)`;
          leg2 = `<span class="ph-p-var">u2</span>=<span class="ph-p-fn">rotr32</span>(<span class="ph-p-var">k</span>*<span class="ph-p-var">s2</span>,<span class="ph-p-var">r2</span>)`;
        } else if (g.hashId === 4) {
          leg1 = `<span class="ph-p-var">u1</span>=<span class="ph-p-fn">rotr32</span>(<span class="ph-p-var">k</span>*<span class="ph-p-var">s1</span>,<span class="ph-p-var">r1</span>)*<span class="ph-p-var">s4</span>`;
          leg2 = `<span class="ph-p-var">u2</span>=<span class="ph-p-fn">rotr32</span>(<span class="ph-p-var">k</span>*<span class="ph-p-var">s2</span>,<span class="ph-p-var">r2</span>)*<span class="ph-p-var">s5</span>`;
        } else if (g.hashId === 5) {
          leg1 = `<span class="ph-p-var">u1</span>=(<span class="ph-p-var">k</span>^(<span class="ph-p-var">k</span>&gt;&gt;<span class="ph-p-var">r1</span>))*<span class="ph-p-var">s1</span>`;
          leg2 = `<span class="ph-p-var">u2</span>=(<span class="ph-p-var">k</span>^(<span class="ph-p-var">k</span>&gt;&gt;<span class="ph-p-var">r2</span>))*<span class="ph-p-var">s2</span>`;
        } else {
          leg1 = `<span class="ph-p-var">p1</span>=<span class="ph-p-var">k</span>*<span class="ph-p-var">s1</span>; <span class="ph-p-var">u1</span>=(<span class="ph-p-var">p1</span>^(<span class="ph-p-var">p1</span>&gt;&gt;<span class="ph-p-var">r1</span>))*<span class="ph-p-var">s4</span>`;
          leg2 = `<span class="ph-p-var">p2</span>=<span class="ph-p-var">k</span>*<span class="ph-p-var">s2</span>; <span class="ph-p-var">u2</span>=(<span class="ph-p-var">p2</span>^(<span class="ph-p-var">p2</span>&gt;&gt;<span class="ph-p-var">r2</span>))*<span class="ph-p-var">s5</span>`;
        }
        return [
          `${leg1}; <span class="ph-p-var">v1</span>=(<span class="ph-p-var">u1</span>*<span class="ph-p-num">${g.bank1}ULL</span>)&gt;&gt;<span class="ph-p-num">32</span>;`,
          `${leg2}; <span class="ph-p-var">v2</span>=(<span class="ph-p-var">u2</span>*<span class="ph-p-num">${g.bank2}ULL</span>)&gt;&gt;<span class="ph-p-num">32</span>;`,
          `<span class="ph-p-kw">return</span> (<span class="ph-p-fn">B1</span>[<span class="ph-p-var">v1</span>] + <span class="ph-p-fn">B2</span>[<span class="ph-p-var">v2</span>])${retMask};`,
        ].join("\n");
      }

      const hMaskHex = `0x${(g.hashMask >>> 0).toString(16).toUpperCase()}`;
      let v1Expr;
      let v2Expr;
      if (g.hashId === 2) {
        v1Expr = `(<span class="ph-p-var">k</span> * <span class="ph-p-var">s1</span>) &gt;&gt; <span class="ph-p-num">${g.hashShift}</span>`;
        v2Expr = `(<span class="ph-p-var">k</span> * <span class="ph-p-var">s2</span>) &gt;&gt; <span class="ph-p-num">${g.hashShift}</span>`;
      } else if (g.hashId === 1) {
        v1Expr = `((<span class="ph-p-var">k</span> * <span class="ph-p-var">s1</span>) &gt;&gt; <span class="ph-p-var">r1</span>) &amp; <span class="ph-p-cn">${hMaskHex}</span>`;
        v2Expr = `((<span class="ph-p-var">k</span> * <span class="ph-p-var">s2</span>) &gt;&gt; <span class="ph-p-var">r2</span>) &amp; <span class="ph-p-cn">${hMaskHex}</span>`;
      } else if (g.hashId === 3) {
        v1Expr = `<span class="ph-p-fn">rotr32</span>(<span class="ph-p-var">k</span> * <span class="ph-p-var">s1</span>, <span class="ph-p-var">r1</span>) &gt;&gt; <span class="ph-p-num">${g.hashShift}</span>`;
        v2Expr = `<span class="ph-p-fn">rotr32</span>(<span class="ph-p-var">k</span> * <span class="ph-p-var">s2</span>, <span class="ph-p-var">r2</span>) &gt;&gt; <span class="ph-p-num">${g.hashShift}</span>`;
      } else if (g.hashId === 4) {
        v1Expr = `(<span class="ph-p-fn">rotr32</span>(<span class="ph-p-var">k</span>*<span class="ph-p-var">s1</span>, <span class="ph-p-var">r1</span>) * <span class="ph-p-var">s4</span>) &gt;&gt; <span class="ph-p-num">${g.hashShift}</span>`;
        v2Expr = `(<span class="ph-p-fn">rotr32</span>(<span class="ph-p-var">k</span>*<span class="ph-p-var">s2</span>, <span class="ph-p-var">r2</span>) * <span class="ph-p-var">s5</span>) &gt;&gt; <span class="ph-p-num">${g.hashShift}</span>`;
      } else if (g.hashId === 5) {
        v1Expr = `((<span class="ph-p-var">k</span> ^ (<span class="ph-p-var">k</span> &gt;&gt; <span class="ph-p-var">r1</span>)) * <span class="ph-p-var">s1</span>) &gt;&gt; <span class="ph-p-num">${g.hashShift}</span>`;
        v2Expr = `((<span class="ph-p-var">k</span> ^ (<span class="ph-p-var">k</span> &gt;&gt; <span class="ph-p-var">r2</span>)) * <span class="ph-p-var">s2</span>) &gt;&gt; <span class="ph-p-num">${g.hashShift}</span>`;
      } else {
        v1Expr = `<span class="ph-p-var">p1</span>=<span class="ph-p-var">k</span>*<span class="ph-p-var">s1</span>; ((<span class="ph-p-var">p1</span>^(<span class="ph-p-var">p1</span>&gt;&gt;<span class="ph-p-var">r1</span>))*<span class="ph-p-var">s4</span>)&gt;&gt;<span class="ph-p-num">${g.hashShift}</span>`;
        v2Expr = `<span class="ph-p-var">p2</span>=<span class="ph-p-var">k</span>*<span class="ph-p-var">s2</span>; ((<span class="ph-p-var">p2</span>^(<span class="ph-p-var">p2</span>&gt;&gt;<span class="ph-p-var">r2</span>))*<span class="ph-p-var">s5</span>)&gt;&gt;<span class="ph-p-num">${g.hashShift}</span>`;
      }

      const arr1 = g.isBipartite ? "B1" : "Assigned";
      const arr2 = g.isBipartite ? "B2" : "Assigned";
      if (g.hashId === 6) {
        const [p1Part, e1Part] = v1Expr.split("; ");
        const [p2Part, e2Part] = v2Expr.split("; ");
        return [
          `${p1Part}; <span class="ph-p-var">v1</span> = ${e1Part};`,
          `${p2Part}; <span class="ph-p-var">v2</span> = ${e2Part};`,
          `<span class="ph-p-kw">return</span> (<span class="ph-p-fn">${arr1}</span>[<span class="ph-p-var">v1</span>] + <span class="ph-p-fn">${arr2}</span>[<span class="ph-p-var">v2</span>])${retMask};`,
        ].join("\n");
      }
      return [
        `<span class="ph-p-var">v1</span> = ${v1Expr};`,
        `<span class="ph-p-var">v2</span> = ${v2Expr};`,
        `<span class="ph-p-kw">return</span> (<span class="ph-p-fn">${arr1}</span>[<span class="ph-p-var">v1</span>] + <span class="ph-p-fn">${arr2}</span>[<span class="ph-p-var">v2</span>])${retMask};`,
      ].join("\n");
    }

    function renderSpecPaneInner() {
      if (needsLocalFile()) return "";
      const g = resolveChmCodeGeometry(
        state.suiteMode === "hash_sweep"
          ? state.codeHashId || state.hashFunctionId
          : state.hashFunctionId,
        state.layoutId
      );
      const classicG = resolveChmCodeGeometry(g.hashId, "classic");
      const frG = resolveChmCodeGeometry(g.hashId, "fastrange");
      const elemTag = g.assignedBytes === 2 ? "u16" : "u32";
      const classicElemTag = classicG.assignedBytes === 2 ? "u16" : "u32";
      const frElemTag = frG.assignedBytes === 2 ? "u16" : "u32";

      let memSummaryHtml;
      if (g.dsInfo.pilotOnly) {
        memSummaryHtml = `
          <strong>1 bucket-pilot <code>u8</code> read + 1 slot probe</strong> (~31.8 KiB total, <code>~2.55 bpk</code>) via <code>CompactPilot</code>.<br/>
          <span class="ph-bench-mem-good">Fits comfortably inside mobile L1D cache without needing a 32-bit <code>DownsizeBitmap</code>.</span>
        `;
      } else {
        const bankGeometryHtml = g.isBipartite
          ? `2 disjoint banks (<code>Bank1[${g.bank1.toLocaleString()}]</code> + <code>Bank2[${g.bank2.toLocaleString()}]</code>)`
          : `1 unified bank (<code>Assigned[${g.totalElements.toLocaleString()}]</code>)`;
        let deltaHtml;
        if (g.resized2x) {
          deltaHtml = `<span class="ph-bench-mem-warn">1-resize 2&times; bank fixed seed (${
            g.isBipartite
              ? `${g.bank1.toLocaleString()} + ${g.bank2.toLocaleString()}`
              : g.totalElements.toLocaleString()
          } <code>${elemTag}</code> slots) — initial 1&times; banks had 0% observed solve rate due to equal-sum 4-cycles / critical load.</span>`;
        } else if (g.isFastRange && classicG.tableBytes > g.tableBytes * 1.15) {
          const ratio = (classicG.tableBytes / g.tableBytes).toFixed(2);
          deltaHtml = `<span class="ph-bench-mem-good">vs Classic Pow2 on ${g.n.toLocaleString()} keys: <strong>${ratio}× smaller</strong> (${formatBytes(
            g.tableBytes
          )} ${elemTag} vs ${formatBytes(
            classicG.tableBytes
          )} ${classicElemTag}) → avoids cache-cliff stalls.</span>`;
        } else if (!g.isFastRange && g.n > 32767 && g.n <= 65536) {
          const ratio = (g.tableBytes / frG.tableBytes).toFixed(2);
          deltaHtml = `<span class="ph-bench-mem-warn">Crosses 32,767-key <code>u16</code> ceiling → promotes to ${formatBytes(
            g.tableBytes
          )} <code>u32</code> (FastRange stays ${formatBytes(
            frG.tableBytes
          )} <code>${frElemTag}</code>, ${ratio}× smaller).</span>`;
        } else if (g.isCacheSkew) {
          deltaHtml = `<span class="ph-bench-mem-good">Page-skewed Bank 1 (${g.bank1.toLocaleString()} ≠ ${g.bank2.toLocaleString()}) breaks L1D/L2 set-associative bank conflicts.</span>`;
        } else if (g.isFastRange) {
          deltaHtml = `<span class="ph-bench-mem-good">Smooth ~2.10N sizing holds compact <code>u16</code> up to 65,536 keys &amp; supports key <code>0</code>.</span>`;
        } else if (g.isBipartite) {
          deltaHtml = `<span style="color:var(--phb-muted);">Pre-folded Bank 2 base offset adds 0 lookup ops; zero-key safe &amp; self-loop free.</span>`;
        } else {
          deltaHtml = `<span style="color:var(--phb-muted);">Saves 2 <code>mulhi</code> ops (~1 cyc faster in L1), but jumps 4× to <code>u32</code> above 32,767 keys; non-zero keys only.</span>`;
        }

        memSummaryHtml = `
          <strong>2 independent parallel <code>${elemTag}</code> loads</strong> across ${bankGeometryHtml} = <strong>${formatBytes(
            g.tableBytes
          )}</strong> (<code>${g.bitsPerKey.toFixed(2)} bpk</code>) · <strong>0 descriptor loads</strong> in RawDog/AOT.<br/>
          ${deltaHtml}
        `;
      }

      const memRefsCell = g.dsInfo.pilotOnly ? "1× u8" : `2× ${elemTag}`;
      const activeMatrixHashId =
        state.suiteMode === "hash_sweep"
          ? state.codeHashId || state.hashFunctionId
          : state.hashFunctionId;
      const rowsHtml = HASH_SPEC_MATRIX.map((row) => {
        const hashMeta =
          HASH_CATALOG.find((h) => h.id === row.id) || HASH_CATALOG[0];
        const isSelected = activeMatrixHashId === row.id;
        const isSweep = state.suiteMode === "hash_sweep";
        const rowCls = [
          "ph-bench-spec-row",
          isSelected ? "is-selected" : "",
          isSweep ? "is-sweep-target" : "",
        ]
          .filter(Boolean)
          .join(" ");
        const mathHtml = g.isFastRange ? row.frMathHtml : row.pow2MathHtml;
        const opsText = g.isFastRange ? row.frOps : row.pow2Ops;
        const cycText = g.isFastRange ? row.frCyc : row.pow2Cyc;
        const l1Class = g.isFastRange ? row.frL1Class : row.pow2L1Class;
        const simdNative = g.isFastRange
          ? row.frSimdNative
          : row.pow2SimdNative;
        const solveSpec = estimateSolveProbSpec(g.dsInfo, g, row.id);
        const rowPol = solveSpec.policy;
        const rowBudget = effectiveBudgetForRow(row.id);
        const prefix = isSelected ? "★ " : isSweep ? "• " : "";
        const n99Pfx = rowPol && rowPol.isUpperBound ? ">" : "~";
        const probTip =
          rowPol && !rowPol.pilotOnly
            ? `Observed ${rowPol.perTryLabel} (${rowPol.withinBudgetLabel} chance within ${rowBudget.toLocaleString()} attempts) · ${n99Pfx}${rowPol.attemptsFor99.toLocaleString()} attempts required for 99% solve probability`
            : "";
        let budgetCellHtml;
        if (rowPol && rowPol.pilotOnly) {
          budgetCellHtml = "—";
        } else if (rowPol && rowPol.useFixedSeed) {
          const chipTip = `Fixed seed active: ${rowPol.withinBudgetLabel} chance within ${rowBudget.toLocaleString()} attempts (${rowPol.perTryLabel}); requires ${n99Pfx}${rowPol.attemptsFor99.toLocaleString()} attempts for 99% solve probability${
            rowPol.resized2x ? " (1-resize 2× banks)" : ""
          }`;
          budgetCellHtml = `<span class="ph-seed-chip" title="${escapeHtml(
            chipTip
          )}">Fixed ${escapeHtml(
            formatCompactAttempts(rowPol.attemptsFor99, rowPol.isUpperBound)
          )}</span>`;
        } else {
          const liveTip =
            rowPol && rowPol.attemptsFor99
              ? `Live solve up to ${rowBudget.toLocaleString()} attempts (${n99Pfx}${rowPol.attemptsFor99.toLocaleString()} attempts needed for 99% solve probability)`
              : "";
          budgetCellHtml = `<span title="${escapeHtml(
            liveTip
          )}">${rowBudget.toLocaleString()}</span>`;
        }

        return `
          <tr class="${rowCls}" data-phb-select-hash="${row.id}">
            <td><button type="button" class="ph-spec-hash-btn" aria-pressed="${isSelected}">${prefix}${escapeHtml(
              row.name
            )}</button></td>
            <td class="ph-spec-math">${mathHtml}</td>
            <td>${escapeHtml(opsText)}</td>
            <td><span class="ph-heat-pill ${l1Class}">${escapeHtml(
              cycText
            )}</span></td>
            <td><span class="ph-heat-pill ${solveSpec.heatClass}" title="${escapeHtml(
              probTip
            )}">${escapeHtml(solveSpec.label)}</span></td>
            <td>${escapeHtml(memRefsCell)}</td>
            <td><span class="ph-simd-chip ${
              simdNative ? "ph-simd-native" : "ph-simd-emul"
            }">${simdNative ? "1:1 native" : "rotr=3 ops"}</span></td>
            <td>${budgetCellHtml}</td>
          </tr>
        `;
      }).join("");

      return `
        <div class="ph-bench-mem-strip">
          <div>
            <div class="ph-bench-spec-title">
              ${tipHeadingHtml(
                "spec-mem-refs",
                "Active Layout Memory Refs & Cache Footprint"
              )}
              <span class="ph-bench-spec-meta-tag">${escapeHtml(
                g.graphName
              )} · N=${g.n.toLocaleString()}</span>
            </div>
            <div class="ph-bench-mem-body">${memSummaryHtml}</div>
          </div>
          <div>
            <div class="ph-bench-spec-title">
              ${tipHeadingHtml("spec-pipeline", "Active 2-Leg Lookup Pipeline")}
              <span class="ph-bench-spec-meta-tag">${escapeHtml(
                g.hashName
              )}</span>
            </div>
            <div class="ph-bench-pipeline-box">${renderCondensedPipelineHtml(
              g
            )}</div>
          </div>
        </div>

        <div class="ph-bench-spec-matrix-wrap">
          <table class="ph-bench-spec-matrix" aria-label="Curated PerfectHash Function Cost & Solve Probability Matrix">
            <thead>
              <tr>
                <th>${tipHeadingHtml("col-hash", "Curated Hash")}</th>
                <th>${tipHeadingHtml(
                  "col-math",
                  g.isFastRange
                    ? "Condensed Leg Math (FastRange)"
                    : "Condensed Leg Math (Pow2)"
                )}</th>
                <th>${tipHeadingHtml("col-alu", "2-Leg ALU Ops")}</th>
                <th>${tipHeadingHtml("col-l1", "~L1 Hit")}</th>
                <th>${tipHeadingHtml("col-solve-prob", "Solve Prob")}</th>
                <th>${tipHeadingHtml("col-mem", "Mem Refs")}</th>
                <th>${tipHeadingHtml("col-simd", "SIMD128")}</th>
                <th>${tipHeadingHtml("col-budget", "Budget")}</th>
              </tr>
            </thead>
            <tbody>
              ${rowsHtml}
            </tbody>
          </table>
        </div>
      `;
    }

    function isHashDropdownLocked() {
      const dsInfo = resolveActiveDatasetInfo();
      return (
        state.running ||
        state.suiteMode === "hash_sweep" ||
        dsInfo.pilotOnly ||
        (state.datasetId === "custom" && state.customUpload?.kind === "bundle")
      );
    }

    function selectHashFromMatrix(nextHashId) {
      if (state.running) return;
      const dsInfo = resolveActiveDatasetInfo();
      if (
        dsInfo.pilotOnly ||
        (state.datasetId === "custom" && state.customUpload?.kind === "bundle")
      ) {
        return;
      }
      if (state.suiteMode === "hash_sweep") {
        // In 6-hash sweep mode all 6 hashes run; clicking a row previews that
        // hash's 2-leg pipeline and Code Explorer without mutating #phb-hash.
        state.codeHashId = nextHashId;
        updateSpecPaneDom();
        updateCodeExplorerDom();
        return;
      }
      state.hashFunctionId = nextHashId;
      state.codeHashId = nextHashId;
      const hashEl = host.querySelector("#phb-hash");
      if (hashEl) {
        hashEl.value = String(nextHashId);
      }
      if (!state.solveCapEditedByUser) {
        state.maxSolveAttempts = recommendedSolveAttempts(
          state.suiteMode,
          state.hashFunctionId
        );
        const capEl = host.querySelector("#phb-solve-cap");
        if (capEl) capEl.value = String(state.maxSolveAttempts);
      }
      updateSpecPaneDom();
      updateCodeExplorerDom();
    }

    function bindSpecPaneListeners() {
      const pane = host.querySelector("#phb-spec-pane");
      if (!pane) return;
      pane.querySelectorAll("[data-phb-select-hash]").forEach((rowEl) => {
        const hashId = Number(rowEl.getAttribute("data-phb-select-hash")) || 5;
        rowEl.addEventListener("click", () => {
          selectHashFromMatrix(hashId);
        });
      });
    }

    function updateSpecPaneDom() {
      const pane = host.querySelector("#phb-spec-pane");
      if (pane) {
        pane.innerHTML = renderSpecPaneInner();
        bindSpecPaneListeners();
      }
      const hintEl = host.querySelector("#phb-workload-hint");
      if (hintEl) {
        hintEl.innerHTML = describeWorkloadHintHtml(resolveActiveDatasetInfo());
      }
      updateFixedSeedNoticeDom();
      updateResultsStaleDom();
      if (document.querySelector(".ph-tip-popover")) {
        window.dispatchEvent(new Event("resize"));
      }
    }

    function render() {
      host.querySelector("dialog.ph-bench-submit")?.close();
      const activeDsInfo = resolveActiveDatasetInfo();
      const needsFile = needsLocalFile();
      const seedNotice = renderFixedSeedNoticeInner();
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
          : needsFile ? '<option value="custom" selected>Custom workload (reload file)</option>' : "",
      ].join("");

      const hashOptionsHtml = HASH_CATALOG.map(
        (h) =>
          `<option value="${h.id}" ${
            state.hashFunctionId === h.id ? "selected" : ""
          }>${escapeHtml(h.name)}</option>`
      ).join("");

      const SHORT_LAYOUT_LABELS = {
        fastrange: "FastRange (~2.10N)",
        fastrange_skew: "FastRange + CacheSkew",
        classic: "Classic Pow2 (And)",
        bipartite: "Bipartite Pow2 (And)",
      };
      const layoutOptionsHtml = Object.values(LAYOUT_CATALOG)
        .map(
          (l) =>
            `<option value="${escapeHtml(l.id)}" ${
              state.layoutId === l.id ? "selected" : ""
            }>${escapeHtml(SHORT_LAYOUT_LABELS[l.id] || l.label)}</option>`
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
              <p class="ph-bench-eyebrow">${tipHeadingHtml(
                "lab-overview",
                "Live Demo · On-Device WebAssembly Playground"
              )}</p>
              <h2 class="ph-bench-title">In-Browser Solver, RawDog-WASM JIT &amp; Device Benchmark</h2>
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

          <div class="ph-bench-config-split">
            <div class="ph-bench-controls">
              <div class="ph-bench-controls-grid">
                <div class="ph-bench-field ph-bench-field-full">
                  <span class="ph-bench-field-label">${tipHeadingHtml(
                    "field-workload",
                    "Key Set / Workload",
                    'id="phb-lbl-dataset"'
                  )}</span>
                  <select id="phb-dataset" aria-labelledby="phb-lbl-dataset" ${
                    state.running ? "disabled" : ""
                  }>
                    ${datasetOptionsHtml}
                  </select>
                  <div class="ph-bench-workload-hint" id="phb-workload-hint">${describeWorkloadHintHtml(
                    activeDsInfo
                  )}</div>
                </div>

                <div class="ph-bench-field">
                  <span class="ph-bench-field-label">${tipHeadingHtml(
                    "field-layout",
                    "Chm01 Graph Layout",
                    'id="phb-lbl-layout"'
                  )}</span>
                  <select id="phb-layout" aria-labelledby="phb-lbl-layout" ${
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
                  <span class="ph-bench-field-label">${tipHeadingHtml(
                    "field-hash",
                    "Curated Hash Function",
                    'id="phb-lbl-hash"'
                  )}</span>
                  <select id="phb-hash" aria-labelledby="phb-lbl-hash" ${
                    isHashDropdownLocked() ? "disabled" : ""
                  }>
                    ${hashOptionsHtml}
                  </select>
                </div>

                <div class="ph-bench-field">
                  <span class="ph-bench-field-label">${tipHeadingHtml(
                    "field-budget",
                    "Solve Budget",
                    'id="phb-lbl-budget"'
                  )}</span>
                  <select id="phb-solve-cap" aria-labelledby="phb-lbl-budget" ${
                    state.running ? "disabled" : ""
                  }>
                    ${[
                      [128, "128 attempts (Fast Probe)"],
                      [256, "256 attempts (Mobile Quick)"],
                      [512, "512 attempts (XorShift)"],
                      [2048, "2,048 attempts (Extended)"],
                      [4096, "4,096 attempts (MSR / Rotate)"],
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
                  <span class="ph-bench-field-label">${tipHeadingHtml(
                    "field-preset",
                    "Timing Preset",
                    'id="phb-lbl-preset"'
                  )}</span>
                  <select id="phb-preset" aria-labelledby="phb-lbl-preset" ${
                    state.running ? "disabled" : ""
                  }>
                    ${presetOptionsHtml}
                  </select>
                </div>

                <div class="ph-bench-field">
                  <span class="ph-bench-field-label">${tipHeadingHtml(
                    "field-contract",
                    "Probe Contract",
                    'id="phb-lbl-contract"'
                  )}</span>
                  <select id="phb-contract" aria-labelledby="phb-lbl-contract" ${
                    state.running ? "disabled" : ""
                  }>
                    <option value="both" ${
                      state.contractMode === "both" ? "selected" : ""
                    }>Throughput + Latency</option>
                    <option value="throughput" ${
                      state.contractMode === "throughput" ? "selected" : ""
                    }>Throughput Only (Streaming)</option>
                    <option value="latency" ${
                      state.contractMode === "latency" ? "selected" : ""
                    }>Latency Only (Pointer-Chase)</option>
                  </select>
                </div>

                <div class="ph-bench-field">
                  <span class="ph-bench-field-label">${tipHeadingHtml(
                    "field-device",
                    "Device Label",
                    'id="phb-lbl-device"'
                  )}</span>
                  <input id="phb-device" aria-labelledby="phb-lbl-device" type="text" value="${escapeHtml(
                    state.deviceName
                  )}" placeholder="e.g. iPhone 17 Pro, iPad Pro M4, Pixel 9 Pro" ${
                    state.running ? "disabled" : ""
                  } />
                </div>
              </div>

              <div class="ph-bench-seed-notice${
                seedNotice.warn ? " ph-bench-seed-notice-warn" : ""
              }" id="phb-seed-notice" role="status" aria-live="polite" ${
                seedNotice.hidden ? "hidden" : ""
              }>${seedNotice.html}</div>

              <div class="ph-bench-left-footer">
                <div class="ph-bench-left-actions">
                  <label class="ph-bench-file-btn">
                    <input id="phb-file" type="file" accept=".keys,.txt,.csv,.phwasm,.phwasm1,application/octet-stream,text/plain,text/csv" hidden ${
                      state.running ? "disabled" : ""
                    } />
                    Load .keys / .phwasm
                  </label>
                  <button type="button" class="ph-bench-run-btn" data-phb-action="run" ${
                    state.running || state.uploadingFile || needsFile ? "disabled" : ""
                  }>
                    ${
                      state.running
                        ? "Running Benchmark..."
                        : state.suiteMode === "hash_sweep"
                          ? "Run 6-Hash Sweep"
                          : "Run PerfectHash Benchmark"
                    }
                  </button>
                  ${
                    state.running
                      ? `<button type="button" class="ph-bench-cancel-btn" data-phb-action="cancel">Cancel</button>`
                      : ""
                  }
                </div>
                <div class="ph-bench-file-status">
                  ${
                    needsFile
                      ? "This shared configuration uses a local file. Load the file again to run."
                      : state.datasetId === "custom" && state.customUpload
                      ? `Active custom file: <strong>${escapeHtml(
                          state.customUpload.fileName
                        )}</strong> (${state.customUpload.count.toLocaleString()} × ${
                          state.customUpload.keyBits
                        }-bit)`
                      : "Runs locally. Standard is the default for submissions. Choose Quick Mobile for a shorter run."
                  }
                </div>
              </div>
            </div>

            ${
              isCompactLayout()
                ? `<div class="ph-bench-run-output" id="phb-run-output">${renderRunOutputInner()}</div>
                   <div class="ph-bench-spec-pane" id="phb-spec-pane">${renderSpecPaneInner()}</div>`
                : `<div class="ph-bench-spec-pane" id="phb-spec-pane">${renderSpecPaneInner()}</div>
                   <div class="ph-bench-run-output" id="phb-run-output">${renderRunOutputInner()}</div>`
            }
          </div>

          ${needsFile ? "" : renderCodeExplorerSection()}
        </div>
      `;

      // Bind interactive listeners
      bindSpecPaneListeners();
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
          updateSpecPaneDom();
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
          updateSpecPaneDom();
          updateCodeExplorerDom();
        });
      }

      const preSel = host.querySelector("#phb-preset");
      if (preSel) {
        preSel.addEventListener("change", () => {
          state.presetId = preSel.value;
          syncUrlQuery();
          updateResultsStaleDom();
        });
      }

      const conSel = host.querySelector("#phb-contract");
      if (conSel) {
        conSel.addEventListener("change", () => {
          state.contractMode = conSel.value;
          syncUrlQuery();
          updateResultsStaleDom();
        });
      }

      const capSel = host.querySelector("#phb-solve-cap");
      if (capSel) {
        capSel.addEventListener("change", () => {
          state.maxSolveAttempts = Number(capSel.value) || 512;
          state.solveCapEditedByUser = true;
          syncUrlQuery();
          updateSpecPaneDom();
          updateCodeExplorerDom();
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
          syncUrlQuery();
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
          syncUrlQuery();
          render();
        });
      });

      host.querySelectorAll('[data-phb-action="submit"]').forEach((btn) => {
        btn.addEventListener("click", () => openSubmission());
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
    "lab-overview": {
      eyebrow: "Live Demo Architecture · 100% Local Execution",
      title: "Interactive WebAssembly Live Demo",
      html: `
        <p>Benchmarks run locally inside a dedicated browser <strong>Web Worker</strong>. Keys stay on your device. You can choose to publish results for bundled workloads after reviewing the files.</p>
        <ul>
          <li><strong>Live On-Device Solving:</strong> Builds genuine collision-free <code>Chm01</code> and <code>CompactPilot</code> minimal perfect hash tables in milliseconds using a freestanding 40 KiB C11 WebAssembly module.</li>
          <li><strong>Runtime Machine-Code Specialization:</strong> Synthesizes a tiny (~500–950 byte) <code>RawDog-WASM</code> binary module in memory with your solved multiplier seeds and array base addresses baked straight into instructions—giving iOS Safari, Android Chrome, and desktop browsers JIT specialization without needing OS-level executable memory permissions.</li>
          <li><strong>Fair Apples-to-Apples Baselines:</strong> Compares PerfectHash directly against <code>-O3</code> C-to-WASM 50%-load linear-probing <code>FlatHash</code>, branchless <code>BinarySearch</code>, and your browser's built-in JavaScript <code>Map.get()</code>.</li>
        </ul>
      `,
    },
    "field-workload": {
      eyebrow: "Input Configuration · Key Distribution & Size",
      title: "Key Set / Workload",
      html: `
        <p>Selects the set of distinct 32-bit or 64-bit integer keys to index and query. Both <strong>how many keys</strong> you have and <strong>how they are spaced</strong> dramatically affect cache speed and solve difficulty:</p>
        <ul>
          <li><strong>Real Windows PE RVAs (<code>HologramWorld-31016</code> &amp; <code>mshtml-37209</code>):</strong> Real compiled function offsets extracted from Windows system binaries. Thousands of keys sit <code>+2</code> or <code>+4</code> bytes apart, which creates arithmetic collision patterns that stress simple single-multiply hashes while highlighting why <code>XorShift</code> hashes solve effortlessly.</li>
          <li><strong>The 32,768-Key Size Cliff (<code>mshtml-37209</code>):</strong> Just above <code>32,767</code> keys, power-of-two layouts must double to <code>131,072</code> slots and widen from 2-byte <code>u16</code> to 4-byte <code>u32</code> entries (jumping 4&times; from <code>128 KiB</code> to <code>512 KiB</code>), whereas <code>FastRange</code> stays inside compact <code>152.8 KiB u16</code>.</li>
          <li><strong>Synthetic Cache-Tier &amp; 64-Bit Streams:</strong> Uniform random sets from <code>4K</code> (fits inside L1 data cache) up to <code>524K</code> (stresses L2 / system-level cache), plus 64-bit sparse bit-downsized and full-entropy <code>CompactPilot</code> sets.</li>
        </ul>
      `,
    },
    "field-layout": {
      eyebrow: "Memory Geometry · Vertex Sizing & Banks",
      title: "Chm01 Graph Layout",
      html: `
        <p>Controls how the solver sizes and splits the <code>Assigned[]</code> helper array in memory. Every <code>Chm01</code> lookup hashes a key twice to read two slots and adds them together:</p>
        <ul>
          <li><strong><code>FastRange (~2.10N, zero-safe)</code>:</strong> Allocates two compact side-by-side banks totaling ~<code>2.10 &times; N</code> slots and maps hashes into <code>[0, Bank)</code> using a 64-bit high-multiply (<code>(u * Bank) &gt;&gt; 32</code>) instead of a power-of-two bitmask. Keeps 2-byte <code>u16</code> entries all the way up to <code>65,536</code> keys—avoiding 4&times; power-of-two memory jumps—and safely supports key <code>0</code>.</li>
          <li><strong><code>FastRange + CacheSkew</code>:</strong> Pads Bank 1 by an odd number of cache lines (<code>Bank1 &ne; Bank2</code>) so simultaneous reads to Bank 1 and Bank 2 do not repeatedly compete for the exact same CPU cache set.</li>
          <li><strong><code>Classic Power-of-Two (And)</code>:</strong> Rounds up to <code>2 &times; nextPow2(N)</code> slots in one shared array. Saves two high-multiply instructions (~1 cycle faster when L1-cache resident), but jumps 4&times; in memory above <code>32,767</code> keys and cannot contain literal key <code>0</code> (which would map both legs to slot <code>0</code>).</li>
          <li><strong><code>Bipartite Power-of-Two (And)</code>:</strong> Splits that power-of-two table into two separate halves (<code>Bank 1</code> and <code>Bank 2</code>). Because Bank 2's starting address is baked into the load instruction at compile time, it adds <strong>zero extra runtime instructions</strong> while allowing key <code>0</code>.</li>
        </ul>
      `,
    },
    "field-hash": {
      eyebrow: "Lookup Arithmetic · Speed vs. Mixing Tradeoff",
      title: "Curated Hash Function",
      html: `
        <p>General-purpose hash tables (like <code>std::unordered_map</code> or Rust's <code>HashMap</code>) use heavy 20–40 instruction hashes to defend against unknown future inputs. Because PerfectHash sees your <strong>entire fixed key set upfront</strong>, it can use tiny 2–5 instruction integer mixers:</p>
        <ul>
          <li><strong>Pure Multiply-Shift (<code>MultiplyShiftRX</code>, <code>MultiplyShiftR</code>):</strong> Fewest CPU instructions (fastest raw L1 lookup), ideal for uniform random IDs or spacious power-of-two tables.</li>
          <li><strong>Multiply-Rotate (<code>Mulshrolate2RX</code>, <code>Mulshrolate4RX</code>):</strong> Uses 32-bit bitwise rotation (<code>rotr32</code>) so high and low bits mix together; note that WebAssembly <code>SIMD128</code> lacks a single-instruction vector rotate and emulates it with 3 vector ops.</li>
          <li><strong>XorShift-Multiply (<code>XorShiftMultiplyRX</code>, <code>MultiplyXorShiftMultiplyRX</code>):</strong> Folds upper bits into lower bits with <code>k ^ (k &gt;&gt; r)</code> before multiplying. Maps 1-to-1 to native WebAssembly <code>SIMD128</code> instructions and solves dense, sequential, or strided real-world addresses in ~2–4 tries.</li>
        </ul>
        <p><em>Tip:</em> You can also click any row directly in the 6-hash comparison table on the right to switch hash functions.</p>
      `,
    },
    "field-budget": {
      eyebrow: "Fixed-Size Solver · Maximum Seed Trials",
      title: "Solve Budget",
      html: `
        <p>PerfectHash <strong>never silently grows or bloats your table</strong> when a candidate seed fails. Instead, it locks in the exact target array size first and tests random odd multiplier/shift seeds until one produces a loop-free graph:</p>
        <ul>
          <li><strong>Early Exit on First Winner:</strong> The budget is a <em>ceiling</em>, not a fixed cost. If <code>XorShiftMultiplyRX</code> finds a valid seed on attempt #3 (~1.5 ms), solving finishes immediately whether the budget is <code>512</code> or <code>4,096</code>.</li>
          <li><strong>Automatic Per-Hash Defaults:</strong> Defaults to <code>512</code> attempts for fast-converging <code>XorShift</code> hashes and <code>4,096</code> attempts for pure multiply/rotate hashes (and 6-hash sweeps), which need more draws on tightly spaced keys.</li>
          <li><strong>Automatic Fixed-Seed Fallback (&lt;99% Solve Probability):</strong> Whenever probabilistic observation shows a combo has &lt;99% chance of solving within the active budget (for example, <code>~0.01%/try</code> requiring <code>~46,050</code> attempts for 99% confidence), the benchmark automatically uses a pre-verified fixed seed so runtime lookup latency and throughput can be measured immediately.</li>
        </ul>
      `,
    },
    "field-preset": {
      eyebrow: "Measurement Rigor · Duration vs. Heat",
      title: "Timing Preset",
      html: `
        <p>Controls warmup length and how many interleaved forward/reverse (<code>AB/BA</code>) timing passes each engine runs:</p>
        <ul>
          <li><strong><code>Quick Mobile (~3–5s)</code>:</strong> 5 interleaved passes at 35 ms/pass (200 ms warmup). Great for quick checks on phones before the chassis warms up.</li>
          <li><strong><code>Standard (~8–12s)</code>:</strong> 7 interleaved passes at 55 ms/pass (240 ms warmup). Keeps Safari/Firefox 1 ms timer rounding noise under ~1.8%.</li>
          <li><strong><code>Thorough (~18–25s)</code>:</strong> 9 interleaved passes at 80 ms/pass (360 ms warmup) for tight quartile (<code>IQR</code>) confidence intervals and thermal-drift tracking.</li>
        </ul>
      `,
    },
    "field-contract": {
      eyebrow: "CPU Microarchitecture · Pipelined vs. Serial",
      title: "Probe Contract",
      html: `
        <p>Modern CPUs overlap independent work aggressively, so a hash table has two very different real-world speeds depending on how your code calls it:</p>
        <ul>
          <li><strong>Streaming Throughput (<code>ns/key</code>):</strong> Looks up an array of independent keys back-to-back. Out-of-order CPU pipelines and 4-wide <code>SIMD128</code> vector instructions overlap multiple memory reads in flight at once (often reaching <strong>&lt;1 ns/key</strong>, or over 1 billion keys/sec). Matches batch tokenizers, Analytics/DB hash joins, and asset loaders.</li>
          <li><strong>Dependent Latency (<code>ns/lookup</code>):</strong> Feeds each lookup's returned slot into the index of the <em>next</em> query key. The CPU cannot start lookup <code>i + 1</code> until lookup <code>i</code> finishes from cache, measuring true end-to-end single-lookup turnaround (~8–25 ns). Matches state machines, compilers, and pointer-chasing graph walks.</li>
        </ul>
      `,
    },
    "field-device": {
      eyebrow: "Export Metadata · Local Hardware Tag",
      title: "Device Label",
      html: `
        <p>A human-readable tag (such as <code>iPhone 17 Pro</code>, <code>iPad Pro M4</code>, or <code>Pixel 9 Pro</code>) included when you copy a Markdown summary or download JSON / CSV benchmark results.</p>
        <p>On Chromium browsers, Client Hints pre-fill the detected device model locally when available; the community submission form lets you confirm the model before sharing results.</p>
      `,
    },
    "spec-mem-refs": {
      eyebrow: "Cache & Bandwidth · Why Memory Footprint Matters",
      title: "Active Layout Memory Refs & Cache Footprint",
      html: `
        <p>Shows the exact memory traffic required to answer a single key lookup for your currently selected workload and graph layout:</p>
        <ul>
          <li><strong>2 Parallel Array Reads:</strong> Unlike open-addressing hash tables (which probe sequentially on collisions) or tree/binary search (<code>log2(N)</code> serial dependent reads), a <code>Chm01</code> lookup computes both slot positions <code>v1</code> and <code>v2</code> upfront so the CPU's load units fetch <code>Assigned[v1]</code> and <code>Assigned[v2]</code> <strong>in parallel</strong>.</li>
          <li><strong>0 Descriptor Loads in RawDog &amp; AOT:</strong> Generic C code has to load seeds, shifts, and pointers from a table struct in memory. <code>RawDog-WASM</code> and <code>AOT</code> bake all constants straight into the instruction stream, leaving <em>only</em> the two <code>Assigned[]</code> reads.</li>
          <li><strong>Why <code>u16</code> vs. <code>u32</code> Matters:</strong> Typical mobile/desktop L1 data caches hold <code>32–128 KiB</code> and L2 caches hold <code>512 KiB–4 MiB</code>. Keeping entries as 2-byte <code>u16</code> instead of 4-byte <code>u32</code> halves cache footprint and doubles how many entries fit per 64-byte cache line.</li>
        </ul>
      `,
    },
    "spec-pipeline": {
      eyebrow: "Branchless Kernel · Live 3-Line C Equivalent",
      title: "Active 2-Leg Lookup Pipeline",
      html: `
        <p>Shows the condensed C arithmetic executed on every lookup for your active hash function and graph layout:</p>
        <ul>
          <li><strong>Line 1 &amp; Line 2 (Two Independent Legs):</strong> Computes two distinct vertex positions <code>v1</code> and <code>v2</code> using separate baked-in seed constants (<code>s1, r1</code> and <code>s2, r2</code>). Because Leg 2 does not depend on Leg 1, superscalar CPUs execute both legs simultaneously on parallel integer pipes.</li>
          <li><strong>Line 3 (Collision-Free Slot Sum):</strong> During table construction, the offline graph solver solved for <code>Assigned[]</code> values such that <code>(B1[v1] + B2[v2]) &amp; mask</code> lands on each key's unique slot with <strong>zero <code>if</code> branches, zero key comparisons, and zero collision retries</strong>.</li>
        </ul>
      `,
    },
    "col-hash": {
      eyebrow: "Curated Family · Click Any Row to Select",
      title: "Curated Hash",
      html: `
        <p>The six production-curated hash functions in PerfectHash, ordered from <strong>fewest arithmetic instructions at the top</strong> (<code>MultiplyShiftRX</code>) to <strong>strongest bit mixing at the bottom</strong> (<code>MultiplyXorShiftMultiplyRX</code>).</p>
        <p>Notice how the two heatmap columns move in opposite directions on clustered real-world keys: spending 1–3 extra CPU cycles on mixing turns a rare <code>&lt;0.1%</code> solve rate into an effortless <code>~30%+</code> first-few-tries solve.</p>
      `,
    },
    "col-math": {
      eyebrow: "Per-Leg Formula · Pow2 vs. FastRange Reduction",
      title: "Condensed Leg Math",
      html: `
        <p>Shows the core 32-bit integer expression computed on each of the two hash legs before reading the vertex array:</p>
        <ul>
          <li><strong>Variables:</strong> <code>k</code> is the 32-bit key (after optional 64&rarr;32 downsizing); <code>s</code>, <code>a</code>, <code>b</code> are odd 32-bit multiplier seeds; <code>sh</code> is a shared top-bit right shift; <code>r</code> is a per-leg shift or 32-bit right-rotate (<code>rotr32</code>); <code>M</code> is a power-of-two bitmask.</li>
          <li><strong>Pow2 (<code>v = &hellip;</code>) vs. FastRange (<code>u = &hellip;</code>):</strong> Power-of-two layouts produce the array index <code>v</code> directly via shifting/masking. <code>FastRange</code> produces a full 32-bit hash <code>u</code> first, then scales it smoothly into <code>[0, Bank)</code> via <code>v = ((uint64_t)u * Bank) &gt;&gt; 32</code> (<code>mulhi32</code>).</li>
          <li><strong>Why <code>MultiplyShiftR</code> switches from <code>&gt;&gt; r</code> to <code>rotr32</code> in FastRange (<code>/* FR */</code>):</strong> In Power-of-Two mode, <code>MultiplyShiftR</code> computes <code>((k * s) &gt;&gt; r) &amp; M</code> (distinct from <code>MultiplyShiftRX</code>'s maskless <code>(k * s) &gt;&gt; sh</code>). In <code>FastRange</code>, <code>mulhi32</code> uses the <em>top</em> bits of <code>u</code>—a zero-filling right shift <code>&gt;&gt; r</code> would zero out the top <code>r</code> bits and leave most of the bank unreachable! Promoting <code>&gt;&gt; r</code> to <code>rotr32(k * s, r)</code> preserves all 32 bits before <code>mulhi32</code>. As a side effect, under <code>FastRange</code> both <code>MultiplyShiftR</code> and <code>Mulshrolate2RX</code> compute the same <code>rotr32(k * s, r)</code> formula, differing only in which <code>Seed3</code> bytes hold the rotate counts (<code>Byte1</code>/<code>Byte2</code> vs. <code>Byte2</code>/<code>Byte3</code>).</li>
        </ul>
      `,
    },
    "col-alu": {
      eyebrow: "Instruction Footprint · Both Legs Combined",
      title: "2-Leg ALU Ops",
      html: `
        <p>Total scalar integer arithmetic/logic instructions (<code>ALU ops</code>) executed across <strong>both legs plus the final slot addition and mask</strong> (excluding the two memory load instructions):</p>
        <ul>
          <li><strong>Zero Branches:</strong> Every single op is straight-line register arithmetic (<code>mul</code>, <code>shr</code>, <code>xor</code>, <code>rotr</code>, <code>and</code>, <code>add</code>)—there are no conditional jumps that can stall a CPU via branch misprediction.</li>
          <li><strong>Why Pow2 and FastRange have the same op count:</strong> <code>FastRange</code> replaces each leg's final bit-shift/mask reduction with a 64-bit high-multiply (<code>+FR</code> / <code>mulhi</code>), keeping total instruction count identical (<code>6..12 ops</code>) while adding ~1 cycle of multiply latency.</li>
        </ul>
      `,
    },
    "col-l1": {
      eyebrow: "Lookup Speed Heatmap · Lower Cycles = Faster (Greener)",
      title: "~L1 Hit (Estimated CPU Cycles)",
      html: `
        <p>Approximate single-lookup pipeline latency (in CPU clock cycles) on a modern out-of-order mobile or desktop core when the <code>Assigned[]</code> table fits hot in L1 data cache:</p>
        <ul>
          <li><strong>Green (<code>~5–8 cyc</code>) &rarr; Warm Orange (<code>~10–12 cyc</code>):</strong> Reflects the dependent critical path through Leg 1 / Leg 2 arithmetic plus an L1 cache load (~3–4 cycles) and final addition.</li>
          <li><strong>Throughput vs. Single-Lookup Cycles:</strong> Because a modern core can overlap 4–8 independent lookups at the same time (plus 4 lanes per instruction with <code>SIMD128</code>), streaming batch throughput achieves <strong>~1.5–3 cycles per key (&lt;1 ns/key)</strong> even when a single lookup's end-to-end latency is ~8–10 cycles.</li>
          <li><strong>When Cache Dominates ALU:</strong> Once a table spills out of L1 into L2 or L3 cache (+10–35 cycles per load), saving 3.35&times; memory with <code>FastRange u16</code> matters far more than saving 1–2 ALU cycles with a simpler hash.</li>
        </ul>
      `,
    },
    "col-solve-prob": {
      eyebrow: "Build Reliability Heatmap · Higher % = Easier Solve (Greener)",
      title: "Solve Prob (Per-Attempt Success Rate)",
      html: `
        <p>Empirically observed probability that <strong>one random seed draw</strong> produces a loop-free (acyclic) 2-graph for the active <strong>Key Set</strong> and <strong>Graph Layout</strong> (measured across <code>4,000–500,000</code> <code>perfecthash-core</code> Monte Carlo trials per cell across all 7 bundled Chm01 workloads, and modeled from <code>&radic;(1 &minus; (2N/V)&sup2;)</code> on custom uploads):</p>
        <ul>
          <li><strong>How <code>Chm01</code> Solving Works:</strong> Each key draws an edge between its two candidate vertices <code>(v1, v2)</code>. As long as the graph has <strong>no closed loops (cycles)</strong>, the solver assigns vertex weights in a single linear pass.</li>
          <li><strong>Green (<code>~20%–82% / try</code>):</strong> Solves live in <strong>1–5 random tries</strong> (&lt;2 ms in WebAssembly). Notice how <code>XorShiftMultiplyRX</code> and <code>MultiplyXorShiftMultiplyRX</code> stay bright green even on dense Windows PE function offsets!</li>
          <li><strong>Coral Red (<code>~0.001%–0.9% / try</code>):</strong> On strided or critical-load key sets, single-multiply hashes would require thousands to hundreds of thousands of random attempts for 99% solve confidence (<code>&lceil;ln(0.01) / ln(1 &minus; p)&rceil;</code>)—so the benchmark automatically switches to a pre-verified fixed seed.</li>
        </ul>
        <p><em>Hover any pill or switch Key Set, Graph Layout, and Solve Budget to inspect the exact 99%-confidence attempt count live!</em></p>
      `,
    },
    "col-mem": {
      eyebrow: "Memory Traffic · Parallel Array Reads per Lookup",
      title: "Mem Refs",
      html: `
        <p>Number and element width of memory reads issued per lookup in compiled <code>AOT</code> and <code>RawDog-WASM</code> tiers:</p>
        <ul>
          <li><strong><code>2&times; u16</code>:</strong> Two independent 16-bit unsigned integer loads (4 bytes touched total). Active up to <code>32,767</code> keys in Power-of-Two layouts and up to <code>65,536</code> keys in <code>FastRange</code> layouts.</li>
          <li><strong><code>2&times; u32</code>:</strong> Two independent 32-bit loads (8 bytes touched total) for larger tables whose slot count exceeds <code>65,535</code>.</li>
        </ul>
      `,
    },
    "col-simd": {
      eyebrow: "4-Wide Vectorization · WebAssembly v128 Lowering",
      title: "SIMD128 Vector Fit",
      html: `
        <p>Shows how cleanly each hash function translates into 128-bit WebAssembly vector instructions (<code>wasm-simd128</code>), which hash <strong>4 keys simultaneously</strong> in one register:</p>
        <ul>
          <li><strong><code>1:1 native</code>:</strong> Every operation (<code>i32x4.mul</code>, <code>i32x4.shr_u</code>, <code>v128.xor</code>, <code>v128.and</code>) maps directly to a single WebAssembly SIMD instruction (and a single ARM64 NEON / x86 SSE/AVX instruction).</li>
          <li><strong><code>rotr=3 ops</code>:</strong> WebAssembly <code>SIMD128</code> does not have a dedicated 4-lane 32-bit rotate instruction, so each <code>rotr32(x, r)</code> expands into three vector ops: <code>(x &gt;&gt; r) | (x &lt;&lt; (32 - r))</code>.</li>
        </ul>
      `,
    },
    "col-budget": {
      eyebrow: "Solver Cap or Verified Fixed Seed · 99% Threshold",
      title: "Budget / Seed (Live Cap vs. Fixed Seed)",
      html: `
        <p>Shows either the active live random-solve attempt cap or <strong><code>Fixed &middot; ~nn,nnn</code></strong> when a pre-verified fixed seed will be used:</p>
        <ul>
          <li><strong>Live Solve (<code>128..4,096</code>):</strong> Used whenever the combo's cumulative solve probability within the budget is at least <strong>99%</strong> (<code>budget &ge; &lceil;ln(0.01) / ln(1 &minus; p)&rceil;</code>).</li>
          <li><strong><code>Fixed &middot; ~nn,nnn</code>:</strong> Shown whenever solving within the active budget falls below 99%, displaying the estimated attempts required to reach a 99% solve probability alongside the pre-verified fixed seed used to benchmark runtime lookup latency and throughput directly.</li>
        </ul>
      `,
    },
    "kpi-fastest": {
      eyebrow: "Headline Result · Sustained vs. Peak Speed",
      title: "Fastest Lookup (Median · Best)",
      html: `
        <p>Highlights the winning execution tier on your device across all completed timing passes:</p>
        <ul>
          <li><strong>Big Value (Median <code>ns/key</code>):</strong> The middle pass across all interleaved <code>AB/BA</code> trials—resistant to one-off background OS jitter and representative of repeatable sustained speed.</li>
          <li><strong>Sub-line (Best <code>ns/key</code> &amp; Peak <code>Mkeys/s</code>):</strong> The fastest single calibrated pass observed on your hardware before any thermal clock-speed drop, showing your CPU's true unthrottled speed ceiling.</li>
        </ul>
      `,
    },
    "kpi-speedup": {
      eyebrow: "Baseline Multiplier · PerfectHash vs. Browser Built-in",
      title: "Speedup vs JS Map",
      html: `
        <p>How many times faster the winning WebAssembly PerfectHash tier looked up keys compared to the browser's built-in JavaScript <code>Map.get()</code> running on the exact same query stream (alongside dependent pointer-chasing latency in nanoseconds).</p>
      `,
    },
    "kpi-mphf": {
      eyebrow: "Space Efficiency · Bits per Key",
      title: "Smallest MPHF",
      html: `
        <p>Memory efficiency of the solved minimal perfect hash table measured in <strong>bits per key (<code>bpk</code>)</strong>:</p>
        <ul>
          <li><strong><code>CompactPilot</code> (~2.55–2.68 bits/key):</strong> Approaches the information-theoretic minimum (~1.44 bits/key), fitting 37,000 keys into ~11.6 KiB (smaller than a phone CPU's L1 data cache!) while solving live in milliseconds.</li>
          <li><strong><code>Chm01</code> (~33.6 bits/key in <code>FastRange u16</code>):</strong> Trades ~4 bytes/key of space for ultra-fast 2-parallel-load branchless lookup speed. Compare against ~288+ bits/key for a typical JS <code>Map</code>!</li>
        </ul>
      `,
    },
    "kpi-jit": {
      eyebrow: "Runtime Codegen & Thermal Stability",
      title: "RawDog-WASM JIT & Drift",
      html: `
        <p>Reports how long <code>rawdog-wasm-jit.mjs</code> took to synthesize and compile your custom in-memory <code>.wasm</code> binary module (typically <strong>200–900 microseconds</strong> for an ~800-byte binary!), plus <strong>AB/BA thermal drift</strong> (the percentage speed shift between early passes and late passes as your device warms up).</p>
      `,
    },
    "res-tier": {
      eyebrow: "Leaderboard Column · Lookup Implementation",
      title: "Tier / Engine",
      html: `<p>The specific WebAssembly or JavaScript lookup engine timed in that row. Click the <code>&lt;/&gt;</code> button beside any engine to inspect its exact C11, WebAssembly stack/SIMD, or JS source code below.</p>`,
    },
    "res-footprint": {
      eyebrow: "Leaderboard Column · Lookup Array Size",
      title: "Table Footprint",
      html: `<p>Total lookup data structure bytes and bits per key (<code>bpk</code>) held in memory during queries. Smaller tables stay hot in faster L1/L2 CPU cache levels.</p>`,
    },
    "res-best": {
      eyebrow: "Leaderboard Column · Unthrottled Ceiling",
      title: "Best (ns/key)",
      html: `<p>Fastest single calibrated streaming-batch pass in nanoseconds per key (lower is faster)—captures peak unthrottled silicon speed before thermal clock scaling.</p>`,
    },
    "res-median": {
      eyebrow: "Leaderboard Column · Repeatable Speed",
      title: "Median (ns/key)",
      html: `<p>Middle streaming-batch pass across all interleaved <code>AB/BA</code> passes in nanoseconds per key (lower is faster).</p>`,
    },
    "res-iqr": {
      eyebrow: "Leaderboard Column · Run-to-Run Spread",
      title: "IQR (Q1–Q3)",
      html: `<p>Interquartile range (25th to 75th percentile pass times in <code>ns/key</code>). A tight range means consistent, low-noise hardware measurements.</p>`,
    },
    "res-mkeys": {
      eyebrow: "Leaderboard Column · Lookup Rate",
      title: "Mkeys/s (Med / Peak)",
      html: `<p>Millions of key lookups completed per second on a single thread (<code>1000 / ns_per_key</code>), showing both sustained median rate and unthrottled peak rate (higher is faster).</p>`,
    },
    "res-latency": {
      eyebrow: "Leaderboard Column · Serial Turnaround",
      title: "Latency Med / Best (ns)",
      html: `<p>Dependent pointer-chasing latency in nanoseconds per lookup (lower is faster), where each query key depends on the previous lookup's output so the CPU cannot overlap consecutive lookups.</p>`,
    },
    "res-vsmap": {
      eyebrow: "Leaderboard Column · Relative Speedup",
      title: "vs JS Map",
      html: `<p>Throughput speedup multiple relative to your browser engine's built-in <code>Map.get()</code> on the same device and key set (higher is faster).</p>`,
    },
    "res-compile": {
      eyebrow: "Leaderboard Column · Setup Cost",
      title: "Compile / Solve",
      html: `<p>One-time on-device setup time: either WebAssembly JIT synthesis/compilation microseconds (and byte size) for <code>RawDog-WASM</code>, live graph/pilot solve milliseconds, or <code>Precompiled</code> for ahead-of-time C fixtures.</p>`,
    },
    "res-checksum": {
      eyebrow: "Leaderboard Column · Bit-Exact Agreement",
      title: "Checksum",
      html: `<p>32-bit accumulated result across the timed lookup loop. Matching checksums across <code>AOT</code>, <code>RawDog SIMD128</code>, <code>RawDog Scalar</code>, and <code>Generic Chm01</code> confirm bit-identical answers during timing.</p>`,
    },
    "code-explorer": {
      eyebrow: "Live Disassembly & Source · Inspect Any Variant",
      title: "Variant Kernel Code Explorer",
      html: `<p>Shows the exact C11, WebAssembly <code>SIMD128</code> / scalar bytecode, and JavaScript kernel executed by each benchmark tier—populated automatically with your live-solved multiplier seeds, shifts, masks, and bank sizes after a run.</p>`,
    },
    "code-view": {
      eyebrow: "RawDog-WASM Representation Switcher",
      title: "Code View",
      html: `<p>View the dynamically synthesized <code>RawDog-WASM</code> JIT module in four equivalent forms: familiar <strong>C / SIMD Intrinsics</strong>, top-to-bottom <strong>WASM Stack Ops (Linear)</strong>, the <strong>JS Bytecode Emitter + live <code>.wasm</code> Hex Dump</strong>, or standard <strong>WAT (Lisp S-Expr)</strong>.</p>`,
    },
    "code-hash": {
      eyebrow: "Code Explorer Filter · Hash Kernel",
      title: "Hash Variant",
      html: `<p>Preview how any of the 6 curated hash functions changes the generated C11 and WebAssembly instructions without losing your current benchmark results.</p>`,
    },
    "code-layout": {
      eyebrow: "Code Explorer Filter · Memory Reduction",
      title: "Graph Layout",
      html: `<p>Toggle between <code>FastRange</code> (64-bit high-multiply bank scaling), <code>CacheSkew</code>, <code>ClassicPow2</code>, and <code>BipartitePow2</code> to inspect how bank offsets and reductions lower to machine code.</p>`,
    },
  };

  function initTermTooltips() {
    if (globalThis.PerfectHashTooltips) {
      globalThis.PerfectHashTooltips.register(TERM_TOOLTIPS);
      return;
    }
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
      if (!popover || !trigger || !trigger.isConnected) {
        closePopover();
        return;
      }
      const margin = 12;
      const vw = document.documentElement.clientWidth || window.innerWidth;
      const vh = window.innerHeight;
      const rect = trigger.getBoundingClientRect();
      const popRect = popover.getBoundingClientRect();

      let left = rect.left + rect.width / 2 - popRect.width / 2;
      left = Math.max(margin, Math.min(left, vw - popRect.width - margin));

      let top = rect.bottom + 10;
      if (
        top + popRect.height > vh - margin &&
        rect.top - popRect.height - 10 >= margin
      ) {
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

    // Delegated listeners support both static Quarto prose triggers and
    // dynamically re-rendered headings inside [data-ph-benchmark].
    document.addEventListener(
      "touchstart",
      (ev) => {
        const trigger =
          ev.target && ev.target.closest
            ? ev.target.closest("[data-ph-tip]")
            : null;
        if (trigger) {
          lastTouchTs = Date.now();
        }
      },
      { passive: true }
    );

    document.addEventListener("mouseover", (ev) => {
      if (Date.now() - lastTouchTs < 600) return;
      const trigger =
        ev.target && ev.target.closest
          ? ev.target.closest("[data-ph-tip]")
          : null;
      if (!trigger) return;
      if (activeTrigger && activeTrigger !== trigger && activeTrigger.dataset.phPinned === "1") {
        return;
      }
      openPopover(trigger);
    });

    document.addEventListener("mouseout", (ev) => {
      if (Date.now() - lastTouchTs < 600) return;
      const trigger =
        ev.target && ev.target.closest
          ? ev.target.closest("[data-ph-tip]")
          : null;
      if (!trigger || trigger !== activeTrigger) return;
      if (ev.relatedTarget && trigger.contains(ev.relatedTarget)) return;
      if (popover && ev.relatedTarget && popover.contains(ev.relatedTarget)) {
        return;
      }
      if (trigger.dataset.phPinned === "1") return;
      clearHideTimer();
      hideTimer = setTimeout(closePopover, 160);
    });

    document.addEventListener("focusin", (ev) => {
      if (Date.now() - lastTouchTs < 600) return;
      const trigger =
        ev.target && ev.target.closest
          ? ev.target.closest("[data-ph-tip]")
          : null;
      if (!trigger) return;
      openPopover(trigger);
    });

    document.addEventListener("focusout", (ev) => {
      const trigger =
        ev.target && ev.target.closest
          ? ev.target.closest("[data-ph-tip]")
          : null;
      if (!trigger || trigger !== activeTrigger) return;
      if (trigger.dataset.phPinned === "1") return;
      if (popover && ev.relatedTarget && popover.contains(ev.relatedTarget)) {
        return;
      }
      hideTimer = setTimeout(closePopover, 120);
    });

    document.addEventListener("click", (ev) => {
      const trigger =
        ev.target && ev.target.closest
          ? ev.target.closest("[data-ph-tip]")
          : null;
      if (trigger) {
        ev.preventDefault();
        ev.stopPropagation();
        if (activeTrigger === trigger && popover) {
          if (
            Date.now() - lastTouchTs < 600 ||
            trigger.dataset.phPinned === "1"
          ) {
            trigger.dataset.phPinned = "0";
            closePopover();
          } else {
            trigger.dataset.phPinned = "1";
          }
        } else {
          trigger.dataset.phPinned = "1";
          openPopover(trigger);
        }
        return;
      }
      if (!popover) return;
      if (popover.contains(ev.target)) return;
      closePopover();
    });

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && popover) {
        closePopover();
        return;
      }
      const trigger =
        ev.target && ev.target.closest
          ? ev.target.closest("[data-ph-tip]")
          : null;
      if (trigger && (ev.key === "Enter" || ev.key === " ")) {
        ev.preventDefault();
        ev.stopPropagation();
        if (activeTrigger === trigger && popover) {
          closePopover();
        } else {
          trigger.dataset.phPinned = "1";
          openPopover(trigger);
        }
      }
    });

    window.addEventListener(
      "scroll",
      () => {
        if (popover && activeTrigger) {
          positionPopover(activeTrigger);
        }
      },
      { passive: true }
    );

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
        if (redirectedRun) return offerRestore(host);
        host.innerHTML = `<div class="ph-bench-alert ph-bench-alert-err">Failed initializing PerfectHash WASM Benchmark: ${escapeHtml(
          err && err.message ? err.message : String(err)
        )}</div>`;
      });
    });
  }

  // A later deferred script can still install the shared tooltip controller.
  if (document.readyState === "loading" ||
      (document.readyState === "interactive" && document.currentScript?.defer)) {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
})();
