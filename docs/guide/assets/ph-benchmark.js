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
      layoutFromFlags,
      parseKeysOrBundle,
      formatLeaderboardCsv,
      formatMarkdownSummary,
      supportsWasmSimd128,
    } = sdk;

    const params = new URLSearchParams(window.location.search);
    const initialDataset =
      BUNDLED_DATASETS.find((d) => d.id === params.get("dataset"))?.id ||
      "hologram-31016";
    const initialHashObj =
      HASH_CATALOG.find(
        (h) =>
          h.name.toLowerCase() === (params.get("hash") || "").toLowerCase() ||
          String(h.id) === params.get("hash")
      ) || HASH_CATALOG.find((h) => h.id === 5);
    const initialLayout =
      LAYOUT_CATALOG[params.get("layout")]?.id || "fastrange";
    const initialPreset =
      BENCHMARK_PRESETS[params.get("preset")]?.id ||
      (envInfo.isMobile ? "quick" : "standard");
    const initialSuite =
      params.get("suite") === "hash_sweep" ? "hash_sweep" : "tier_matrix";
    const parsedAttempts = Number(params.get("attempts"));
    const initialMaxAttempts = [128, 256, 512, 2048, 4096].includes(parsedAttempts)
      ? parsedAttempts
      : 512;

    const state = {
      suiteMode: initialSuite, // "tier_matrix" | "hash_sweep"
      datasetId: initialDataset,
      hashFunctionId: initialHashObj.id,
      layoutId: initialLayout,
      presetId: initialPreset,
      maxSolveAttempts: initialMaxAttempts,
      contractMode: "both", // "both" | "throughput" | "latency"
      deviceName: params.get("device") || envInfo.suggestedName,
      deviceEditedByUser: Boolean(params.get("device")),
      customUpload: null, // parsed output of parseKeysOrBundle
      running: false,
      progress: null,
      error: null,
      report: null,
      hashSweepReports: null,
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
      if (state.maxSolveAttempts !== 512) {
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
            const bestChm =
              subReport.results.find((r) => r.id === "rawdog_wasm_simd128") ||
              subReport.results.find((r) => r.id === "rawdog_wasm_scalar") ||
              subReport.results.find((r) => r.id === "generic_wasm_chm01");
            if (bestChm) {
              sweepRows.push({
                ...bestChm,
                id: `sweep_${h.name}`,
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
            }
            const inferredLayout = layoutFromFlags(parsed.header.flags);
            if (inferredLayout && inferredLayout.id) {
              state.layoutId = inferredLayout.id;
            }
          }
        }
        if (state.suiteMode === "hash_sweep" && sweepUnavailableReason()) {
          state.suiteMode = "tier_matrix";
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
              <td><strong>${escapeHtml(r.shortLabel)}</strong></td>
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
                  [512, "512 attempts (Default)"],
                  [2048, "2,048 attempts (Extended)"],
                  [4096, "4,096 attempts (Paper-1 Cap)"],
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
        </div>
      `;

      // Bind interactive listeners
      host.querySelectorAll("[data-phb-suite]").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (state.running) return;
          state.suiteMode = btn.getAttribute("data-phb-suite");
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
            if (ds.defaultHashId) state.hashFunctionId = ds.defaultHashId;
            if (ds.defaultLayout) state.layoutId = ds.defaultLayout;
          }
          syncUrlQuery();
          render();
        });
      }

      const laySel = host.querySelector("#phb-layout");
      if (laySel) {
        laySel.addEventListener("change", () => {
          state.layoutId = laySel.value;
          syncUrlQuery();
        });
      }

      const hashSel = host.querySelector("#phb-hash");
      if (hashSel) {
        hashSel.addEventListener("change", () => {
          state.hashFunctionId = Number(hashSel.value);
          syncUrlQuery();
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
          state.suiteMode = "hash_sweep";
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
