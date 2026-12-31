// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Interactive 4-Section Research Hub, Pinned Sub-Navbar, Left Visual Rails,
// Interactive OpenAlex Lineage Graph, Heat-Mapped Sortable SOTA Table &
// Split-Pane Inline PDF.js / Code Exhibit Reader for https://perfecthash.trent.me/research/

(function () {
  "use strict";

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatCompactCount(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "";
    const val = Number(n);
    if (val >= 1000) {
      return `${(val / 1000).toFixed(val >= 10000 ? 0 : 1)}k`;
    }
    return String(val);
  }

  function formatCommaInt(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "";
    return Number(n).toLocaleString("en-US");
  }

  const CODE_KEYWORDS = new Set([
    "if", "else", "for", "while", "do", "switch", "case", "default", "break",
    "continue", "return", "static", "inline", "const", "extern", "typedef",
    "struct", "union", "enum", "sizeof", "goto", "register", "volatile",
    "constexpr", "template", "typename", "namespace", "class", "public",
    "private", "auto", "bool", "true", "false", "nullptr", "__device__",
    "__global__", "__host__", "__forceinline__", "__shared__", "__restrict__",
    "fn", "pub", "let", "mut", "impl", "use", "mod", "match", "unsafe",
    "final", "package", "import", "throws", "new", "this", "always_ff",
    "posedge", "begin", "end",
  ]);

  const CODE_TYPES = new Set([
    "void", "int", "unsigned", "long", "short", "char", "float", "double",
    "size_t", "uintptr_t", "int32_t", "int64_t", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t", "__uint128_t", "u8", "u16", "u32", "u64", "u128",
    "usize", "isize", "ULONG", "ULONGLONG", "USHORT", "BYTE", "PBYTE",
    "BOOLEAN", "HRESULT", "VOID", "PGRAPH", "cmph_uint32", "cmph_uint8",
    "__m128i", "__m256i", "__m512i", "__mmask16", "uint32x4_t", "uint64x2_t",
    "svuint64_t",
  ]);

  function highlightCodeHtml(code) {
    const re =
      /\/\*[\s\S]*?\*\/|\/\/[^\n]*|#[a-zA-Z_]\w*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b0x[0-9a-fA-F]+(?:u|U|ull|ULL|ul|UL)?\b|\b\d+(?:\.\d+)?(?:u|U|ull|ULL|ul|UL)?\b|\b[A-Za-z_]\w*\b|[+\-*/%&|^~!<>=?:;,.()[\]{}]+|\s+|./g;
    const lines = [""];
    let match;
    while ((match = re.exec(code)) !== null) {
      const text = match[0];
      const nextIdx = re.lastIndex;
      let cls = "";
      if (!/^\s+$/.test(text)) {
        if (text.startsWith("//") || text.startsWith("/*")) {
          cls = "ph-tok-cmt";
        } else if (text.startsWith("#")) {
          cls = "ph-tok-pp";
        } else if (text.startsWith('"') || text.startsWith("'")) {
          cls = "ph-tok-str";
        } else if (/^(?:0x[0-9a-fA-F]+|\d+)/.test(text)) {
          cls = text.includes("0x") ? "ph-tok-cn" : "ph-tok-num";
        } else if (CODE_KEYWORDS.has(text)) {
          cls = "ph-tok-kw";
        } else if (CODE_TYPES.has(text)) {
          cls = "ph-tok-ty";
        } else if (/^(?:_mm|_mm256|_mm512|v[a-z0-9]+q?_u|sv[a-z0-9]+|wasm_)/.test(text)) {
          cls = "ph-tok-simd";
        } else if (/^[A-Z][A-Z0-9_]{2,}$/.test(text)) {
          cls = "ph-tok-cn";
        } else if (/^[A-Za-z_]\w*$/.test(text)) {
          if (/^\s*\(/.test(code.slice(nextIdx, nextIdx + 8))) {
            cls = "ph-tok-fn";
          }
        } else {
          cls = "ph-tok-op";
        }
      }
      const parts = text.split("\n");
      for (let i = 0; i < parts.length; i++) {
        if (i > 0) lines.push("");
        const chunk = parts[i];
        if (!chunk) continue;
        const esc = escapeHtml(chunk);
        lines[lines.length - 1] += cls ? `<span class="${cls}">${esc}</span>` : esc;
      }
    }
    return lines.map((l) => `<span class="ph-code-line">${l}</span>`).join("");
  }

  function currentTheme() {
    if (
      document.body.classList.contains("quarto-dark") ||
      document.documentElement.getAttribute("data-bs-theme") === "dark"
    ) {
      return "dark";
    }
    return "light";
  }

  function lerpChannel(a, b, u) {
    return Math.round(a + (b - a) * u);
  }

  function lerpRgb(c1, c2, u) {
    return [
      lerpChannel(c1[0], c2[0], u),
      lerpChannel(c1[1], c2[1], u),
      lerpChannel(c1[2], c2[2], u),
    ];
  }

  function computePastelHeatStyle(normT) {
    // Mud-free 4-stop pastel scale:
    // 0.00 = Pastel Mint (best) -> 0.34 = Pastel Sky -> 0.67 = Pastel Lavender -> 1.00 = Pastel Blush Rose
    const t = Math.max(0, Math.min(1, normT));
    const isDark = currentTheme() === "dark";

    const bgStops = isDark
      ? [
          [24, 68, 60],   // soft mint-teal slate
          [25, 56, 78],   // soft sky-blue slate
          [40, 44, 72],   // soft periwinkle-lavender slate (zero brown/olive!)
          [74, 38, 56],   // soft blush-berry slate
        ]
      : [
          [209, 250, 229], // #d1fae5 pastel mint
          [224, 242, 254], // #e0f2fe pastel sky
          [237, 233, 254], // #ede9fe pastel lavender
          [255, 228, 230], // #ffe4e6 pastel blush rose
        ];

    const fgStops = isDark
      ? [
          [167, 243, 208], // #a7f3d0 pastel mint ink
          [186, 230, 253], // #bae6fd pastel sky ink
          [221, 214, 254], // #ddd6fe pastel lavender ink
          [254, 205, 211], // #fecdd3 pastel rose ink
        ]
      : [
          [6, 95, 70],     // #065f46 deep mint ink
          [7, 89, 133],    // #075985 deep sky ink
          [76, 29, 149],   // #4c1d95 deep lavender ink
          [159, 18, 57],   // #9f1239 deep rose ink
        ];

    const scaled = t * (bgStops.length - 1);
    const idx = Math.min(bgStops.length - 2, Math.floor(scaled));
    const u = scaled - idx;
    const bg = lerpRgb(bgStops[idx], bgStops[idx + 1], u);
    const fg = lerpRgb(fgStops[idx], fgStops[idx + 1], u);
    return `background:rgb(${bg[0]}, ${bg[1]}, ${bg[2]});color:rgb(${fg[0]}, ${fg[1]}, ${fg[2]});`;
  }

  function mountResearchHub(host) {
    const catalog = globalThis.PERFECTHASH_RESEARCH_DATA;
    if (!catalog) {
      host.innerHTML = `<div class="alert alert-danger">Missing PERFECTHASH_RESEARCH_DATA catalog.</div>`;
      return;
    }

    const registerCatalogTooltips = () => {
      if (globalThis.PerfectHashTooltips && catalog.tooltips) {
        globalThis.PerfectHashTooltips.register(catalog.tooltips);
      }
    };
    registerCatalogTooltips();
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", registerCatalogTooltips, { once: true });
    }

    const existingCallout = host.querySelector(".ph-agent-source-callout");
    const agentCalloutHtml = existingCallout
      ? existingCallout.outerHTML
      : `<div class="ph-agent-source-callout" role="note" aria-label="Agent plain-text source"><strong>Agents:</strong> For a token-efficient plain-text or structured version of all four Research sections, read <a href="../llms-full.txt"><code>llms-full.txt</code></a>, <a href="../llms.txt"><code>llms.txt</code></a>, or <a href="catalog.json"><code>catalog.json</code></a>.</div>`;

    const papersById = catalog.papers || {};
    const entriesById = Object.create(null);
    for (const item of catalog.chronology || []) {
      entriesById[item.id] = item;
    }

    function isLegacyNovelTarget(id) {
      return id === "odd-seeds-and-c2-sieve" || id === "novel-odd-seeds-and-c2-sieve";
    }

    function inferRouteFromHash(hash) {
      const id = String(hash || "").replace(/^#/, "");
      if (!id) return null;
      if (id === "lineage-citation-graph" || id === "phr-lineage-graph") {
        return { view: "chronology", chronMode: "graph" };
      }
      if (
        id.startsWith("foundation-") ||
        id === "lookup-tasks-explained" ||
        id === "sota-cross-hardware-matrix"
      ) {
        return { view: "foundations" };
      }
      if (id.startsWith("novel-") || isLegacyNovelTarget(id)) {
        return { view: "novel" };
      }
      if (id.startsWith("boundary-") || id === "section-boundaries") {
        return { view: "boundaries" };
      }
      if (id.startsWith("entry-") || id.startsWith("era-")) {
        return { view: "chronology", chronMode: "timeline" };
      }
      return null;
    }

    const params = new URLSearchParams(window.location.search);
    const validViews = new Set(["chronology", "foundations", "novel", "boundaries"]);
    const hashRoute = inferRouteFromHash(window.location.hash);
    const initialView = validViews.has(params.get("view"))
      ? params.get("view")
      : (hashRoute && hashRoute.view) || "chronology";
    const rawSubview = params.get("subview") || params.get("mode");
    const initialChronMode =
      rawSubview === "graph"
        ? "graph"
        : rawSubview === "timeline"
          ? "timeline"
          : (hashRoute && hashRoute.chronMode) || "timeline";

    // A direct matrix link needs the full width unless a paper is requested.
    const directMatrix = window.location.hash === "#sota-cross-hardware-matrix"
      && !params.has("doc") && !params.has("exhibit");
    const readerOpenByDefault = !directMatrix && !window.matchMedia("(max-width: 1050px)").matches;
    const startWithPrimedReader =
      params.get("reader") === "open" ||
      (readerOpenByDefault && params.get("reader") !== "closed");
    const sotaCats = (catalog.sota_explorer && catalog.sota_explorer.categories) || [];
    const pillars = catalog.foundations || [];
    const initialFoundations = initialView === "foundations";
    const rawTimelineContract = params.get(initialFoundations ? "timelineContract" : "contract");
    const rawSotaParam =
      params.get("sota") || (initialFoundations ? params.get("contract") : null);
    const matchedSotaCat = sotaCats.find((c) => c.id === rawSotaParam);
    const matchedLegacyContract =
      catalog.sota_matrix?.some((r) => r.contract_id === rawSotaParam) ? rawSotaParam : "all";

    const state = {
      view: initialView,
      chronMode: initialChronMode,
      era: catalog.eras?.some((e) => e.id === params.get("era")) ? params.get("era") : "all",
      topic: catalog.topics?.some((t) => t.id === params.get("topic")) ? params.get("topic") : "all",
      contract: catalog.contracts?.some((c) => c.id === rawTimelineContract)
        ? rawTimelineContract
        : "all",
      sotaContract: matchedLegacyContract,
      pillar: pillars.find((item) => item.id === params.get("pillar"))?.id || "all",
      query: params.get("q") || "",
      // SOTA Multi-Dimensional Explorer state
      sotaCatId: matchedSotaCat
        ? matchedSotaCat.id
        : sotaCats.length
          ? sotaCats[0].id
          : "caller_id_100k",
      sotaMachine: params.get("machine") || "all",
      sotaCase: params.get("workload") || "all",
      sotaGroupMode: "grouped", // "grouped" (machine subrows) | "flat"
      sotaSortKey: "batch_ns",
      sotaSortDir: "asc",
      // Novel Contributions filter
      novelCatFilter: "all",
      // Lineage Graph state
      graphSizing: "citations", // "citations" | "influence" | "uniform"
      graphTopic: "all",
      graphQuery: "",
      graphSelectedId: null,
      graphZoom: 1,
      graphPanX: 0,
      graphPanY: 0,
      // Split Reader state
      readerOpen: startWithPrimedReader,
      readerWidthPct: 45,
      currentViewerSrc: "about:blank",
      currentDocKey: "",
      currentRawPdfHref: "",
      currentOpenHref: "",
      currentShareHref: "",
      readerSource: null,
      currentSourceHref: "",
      currentLabel: "",
      currentKind: "",
      hasLoadedAnySource: false,
    };

    if (startWithPrimedReader) {
      document.body.classList.remove("ph-reader-closed");
    } else {
      document.body.classList.add("ph-reader-closed");
    }

    function paperPage(paperId, value) {
      const page = Math.max(1, Math.floor(Number(value) || 1));
      return Math.min(papersById[paperId]?.pages || Infinity, page);
    }

    function paperHref(paperId, page = 1) {
      return `papers/${encodeURIComponent(paperId)}.pdf#page=${paperPage(paperId, page)}`;
    }

    function exhibitHref(exhibitId) {
      return `exhibits/${encodeURIComponent(exhibitId)}.html`;
    }

    function primaryTargetForEntry(item) {
      if (item.paper_id && papersById[item.paper_id]) {
        return {
          href: paperHref(item.paper_id, 1),
          label: `${item.year} · ${item.title}`,
          paperId: item.paper_id,
          page: 1,
          exhibitId: null,
        };
      }
      if (item.primary_exhibit_id) {
        return {
          href: exhibitHref(item.primary_exhibit_id),
          label: `${item.year} · ${item.title}`,
          paperId: null,
          page: 1,
          exhibitId: item.primary_exhibit_id,
        };
      }
      for (const c of item.citations || []) {
        if (c.exhibit_id) {
          return {
            href: exhibitHref(c.exhibit_id),
            label: c.reader_label || `${item.year} · ${c.label}`,
            paperId: null,
            page: 1,
            exhibitId: c.exhibit_id,
          };
        }
        if (c.paper_id && papersById[c.paper_id]) {
          return {
            href: paperHref(c.paper_id, c.page || 1),
            label: c.reader_label || `${item.year} · ${c.label}`,
            paperId: c.paper_id,
            page: c.page || 1,
            exhibitId: null,
          };
        }
      }
      return null;
    }

    function normalizePaneTarget(rawHref) {
      const targetUrl = new URL(rawHref, window.location.href);
      if (targetUrl.origin !== window.location.origin) {
        return null;
      }
      const isViewer = targetUrl.pathname.endsWith("/pdf-viewer/web/viewer.html");
      const isPdf = /\.pdf$/i.test(targetUrl.pathname);
      if (isViewer || isPdf) {
        const rawFrag = targetUrl.hash.replace(/^#/, "");
        const fragParams = new URLSearchParams(rawFrag);
        if (!fragParams.has("zoom")) {
          fragParams.set("zoom", "page-width");
        }
        if (!fragParams.has("pagemode")) {
          fragParams.set("pagemode", "none");
        }
        let rawPdfUrl;
        let viewerUrl;
        if (isPdf) {
          targetUrl.hash = "";
          rawPdfUrl = targetUrl.toString();
          viewerUrl = new URL("../pdf-viewer/web/viewer.html", window.location.href);
          viewerUrl.searchParams.set("file", rawPdfUrl);
          viewerUrl.hash = fragParams.toString();
        } else {
          viewerUrl = targetUrl;
          viewerUrl.hash = fragParams.toString();
          rawPdfUrl = viewerUrl.searchParams.get("file") || "";
        }
        return {
          kind: "pdf",
          viewerHref: viewerUrl.toString(),
          docKey: `${viewerUrl.origin}${viewerUrl.pathname}${viewerUrl.search}`,
          hash: viewerUrl.hash,
          rawPdfHref: rawPdfUrl,
        };
      }
      return {
        kind: "html",
        viewerHref: targetUrl.toString(),
        docKey: `${targetUrl.origin}${targetUrl.pathname}${targetUrl.search}`,
        hash: targetUrl.hash,
        rawPdfHref: "",
      };
    }

    function syncUrlState() {
      const next = new URL(window.location.href);
      function set(name, value) {
        if (value) next.searchParams.set(name, String(value));
        else next.searchParams.delete(name);
      }
      set("view", state.view !== "chronology" && state.view);
      set("subview", state.view === "chronology" && state.chronMode === "graph" && "graph");
      next.searchParams.delete("mode");
      set("era", state.era !== "all" && state.era);
      set("topic", state.topic !== "all" && state.topic);

      const foundations = state.view === "foundations";
      const defaultSotaCat = sotaCats.length ? sotaCats[0].id : "caller_id_100k";
      const activeSotaCat = state.sotaCatId !== defaultSotaCat ? state.sotaCatId : "";
      set("contract", !foundations && state.contract !== "all" && state.contract);
      set("timelineContract", foundations && state.contract !== "all" && state.contract);
      set("sota", activeSotaCat || (state.sotaContract !== "all" && state.sotaContract));
      set("machine", foundations && state.sotaMachine !== "all" && state.sotaMachine);
      set("workload", foundations && state.sotaCase !== "all" && state.sotaCase);
      set("pillar", state.pillar !== "all" && state.pillar);
      set("q", state.query.trim());

      const source = state.readerOpen && state.readerSource;
      set("doc", source?.paper || source?.exhibit);
      set("page", source?.paper && source?.page > 1 ? source.page : "");
      next.searchParams.delete("exhibit");
      const readerMode = state.readerOpen ? "open" : "closed";
      set("reader", !source && state.readerOpen !== readerOpenByDefault && readerMode);
      set("readerWidth", state.readerWidthPct !== 45 && state.readerWidthPct);
      if (source) state.currentShareHref = next.href;
      if (next.href !== window.location.href) {
        window.history.replaceState(window.history.state, "", next);
      }
    }

    function renderSourcePill(cite) {
      if (cite.exhibit_id) {
        const href = exhibitHref(cite.exhibit_id);
        return `<a class="ph-source-pill ph-source-pill-exhibit" href="${escapeHtml(
          href
        )}" data-source="1" data-exhibit-id="${escapeHtml(
          cite.exhibit_id
        )}" data-source-label="${escapeHtml(
          cite.reader_label || cite.label
        )}">${escapeHtml(cite.label)}</a>`;
      }
      const pInfo = papersById[cite.paper_id];
      const page = cite.page || 1;
      const href = paperHref(cite.paper_id, page);
      const pageSuffix = pInfo && !cite.page ? ` (${pInfo.pages}p)` : "";
      return `<a class="ph-source-pill" href="${escapeHtml(
        href
      )}" data-source="1" data-source-id="${escapeHtml(
        cite.paper_id
      )}" data-page="${page}" data-source-label="${escapeHtml(
        cite.reader_label || `${cite.label}`
      )}">${escapeHtml(cite.label + pageSuffix)}</a>`;
    }

    function renderCodeBlock(sample) {
      if (!sample || !sample.code) return "";
      const highlighted = highlightCodeHtml(sample.code.trimEnd());
      return `
        <div class="ph-code-sample">
          <div class="ph-code-sample-hdr">
            <span class="ph-code-sample-title">${escapeHtml(sample.title || "Reference Kernel")}</span>
            <div class="ph-code-sample-actions">
              <span class="ph-code-lang-badge">${escapeHtml(sample.lang_badge || "C11")}</span>
              <button type="button" class="ph-code-copy-btn" data-phr-copy-code="${encodeURIComponent(
                sample.code.trimEnd()
              )}">Copy</button>
            </div>
          </div>
          <pre class="ph-code-pre"><code>${highlighted}</code></pre>
        </div>
      `;
    }

    function renderPerfCompare(perf, labels = null) {
      if (!perf) return "";
      const l1 = (labels && labels[0]) || "Published Flagship Claim";
      const l2 = (labels && labels[1]) || "Modern Fleet Re-Benchmark";
      const l3 = (labels && labels[2]) || "PerfectHash (Same Task)";
      return `
        <div class="ph-perf-compare">
          <div class="ph-perf-hdr">
            <span>Empirical Profile &amp; Apples-to-Apples Comparison</span>
            <span>${escapeHtml(perf.contract_label || "Matched")}</span>
          </div>
          <div class="ph-perf-grid">
            <div class="ph-perf-cell">
              <span class="ph-perf-cell-lbl">${escapeHtml(l1)}</span>
              <div>${perf.claimed_html}</div>
            </div>
            <div class="ph-perf-cell">
              <span class="ph-perf-cell-lbl">${escapeHtml(l2)}</span>
              <div>${perf.rerun_html}</div>
            </div>
            <div class="ph-perf-cell ph-perf-cell-ph">
              <span class="ph-perf-cell-lbl">${escapeHtml(l3)}</span>
              <div>${perf.perfecthash_html}</div>
            </div>
          </div>
        </div>
      `;
    }

    function renderLineageBox(item) {
      const prev = item.builds_upon || [];
      const next = item.built_upon_by || [];
      const phLinks = item.perfecthash_links || [];
      if (!prev.length && !next.length && !phLinks.length) return "";

      const renderRefChip = (targetId) => {
        const target = entriesById[targetId];
        if (!target) return "";
        return `<a class="ph-lineage-chip" href="#entry-${escapeHtml(
          target.id
        )}" data-phr-jump="${escapeHtml(target.id)}">${escapeHtml(
          `${target.short_label || target.title} (${target.year})`
        )}</a>`;
      };

      const prevHtml = prev.map(renderRefChip).filter(Boolean).join("");
      const nextHtml = next.map(renderRefChip).filter(Boolean).join("");
      const phHtml = phLinks
        .map(
          (lnk) =>
            `<a class="ph-lineage-chip ph-lineage-chip-ph" href="${escapeHtml(
              lnk.href
            )}" ${
              lnk.jump_view
                ? `data-phr-switch-view="${escapeHtml(
                    lnk.jump_view
                  )}" data-phr-target="${escapeHtml(lnk.target_id || "")}"`
                : ""
            }>PerfectHash: ${escapeHtml(lnk.label)} &rarr;</a>`
        )
        .join("");

      return `
        <div class="ph-lineage-box">
          ${
            prevHtml
              ? `<div class="ph-lineage-row"><span class="ph-lineage-lbl">&larr; Builds upon:</span>${prevHtml}</div>`
              : ""
          }
          ${
            nextHtml || phHtml
              ? `<div class="ph-lineage-row"><span class="ph-lineage-lbl">Built upon by &rarr;</span>${nextHtml}${phHtml}</div>`
              : ""
          }
        </div>
      `;
    }

    function citationLabel(info, compact = false) {
      if (info.kind === "group") {
        return compact ? `${info.works.length}src` : info.display_label;
      }
      if (info.kind === "versioned") return compact ? "Ed." : info.display_label;
      if (info.kind === "codebase") return compact ? "Code" : "Codebase";
      if (info.kind === "documentation") return compact ? "Docs" : "Documentation";
      if (info.kind === "presentation") return compact ? "Talk" : "Presentation";
      const count = info.cited_by_count;
      if (count == null) return compact ? "N/A" : "No verified count";
      if (compact) return formatCompactCount(count);
      return `${formatCommaInt(count)} OpenAlex citation${count === 1 ? "" : "s"}`;
    }

    function renderCitationWork(work) {
      const scope = work.count_scope === "reprint" ? " reprint"
        : work.count_scope === "merged_journal_record" ? " merged journal record" : "";
      const edition = work.openalex_year ? ` (${work.openalex_year}${scope})` : "";
      const label = escapeHtml(citationLabel(work));
      const count = work.openalex_id
        ? `<a href="https://openalex.org/${escapeHtml(work.openalex_id)}" target="_blank" rel="noopener noreferrer">${label} &nearr;</a>`
        : label;
      return `<li>${escapeHtml(work.title + edition)} &middot; ${count}</li>`;
    }

    function renderCitationBadge(item) {
      const cinfo = item.citation_info;
      if (!cinfo) return "";
      const label = escapeHtml(citationLabel(cinfo));
      if (cinfo.works?.length) {
        return `<details class="ph-cite-works">
          <summary class="ph-cite-badge">${label} &middot; OpenAlex</summary>
          <ul>${cinfo.works.map(renderCitationWork).join("")}</ul>
        </details>`;
      }
      return `<span role="button" tabindex="0" class="ph-cite-badge ph-term-tip" data-ph-tip="openalex-citations" aria-expanded="false">${label}</span>`;
    }

    function renderChronologyCard(item) {
      const primaryPaper = item.paper_id ? papersById[item.paper_id] : null;
      const titleInner = primaryPaper
        ? `<a href="${escapeHtml(
            paperHref(item.paper_id, 1)
          )}" data-source="1" data-source-id="${escapeHtml(
            item.paper_id
          )}" data-page="1" data-source-label="${escapeHtml(
            `${item.year} · ${item.title}`
          )}">${escapeHtml(item.title)}</a>`
        : item.primary_exhibit_id
          ? `<a href="${escapeHtml(
              exhibitHref(item.primary_exhibit_id)
            )}" data-source="1" data-exhibit-id="${escapeHtml(
              item.primary_exhibit_id
            )}" data-source-label="${escapeHtml(
              `${item.year} · ${item.title}`
            )}">${escapeHtml(item.title)}</a>`
          : escapeHtml(item.title);

      const cites = [];
      if (primaryPaper) {
        cites.push({
          paper_id: item.paper_id,
          label: "Read PDF",
          reader_label: `${item.year} · ${item.title}`,
        });
      }
      for (const c of item.citations || []) {
        cites.push(c);
      }
      const sourcePillsHtml = cites.map(renderSourcePill).join("");
      const repoPillsHtml = (item.repos || [])
        .map(
          (r) =>
            `<a class="ph-repo-pill" href="${escapeHtml(
              r.url
            )}" target="_blank" rel="noopener noreferrer">${escapeHtml(
              r.label
            )} &nearr;</a>`
        )
        .join("");

      return `
        <article class="ph-entry-card" id="entry-${escapeHtml(item.id)}" data-phr-spy-id="entry-${escapeHtml(
          item.id
        )}" data-phr-year="${escapeHtml(item.year)}">
          <div class="ph-entry-top">
            <div class="ph-entry-year-row">
              <span class="ph-year-badge">${escapeHtml(item.year_display || item.year)}</span>
              <span class="ph-cat-chip">${escapeHtml(item.topic_label)}</span>
              ${
                item.contract_label
                  ? `<span class="ph-contract-chip">${escapeHtml(item.contract_label)}</span>`
                  : ""
              }
            </div>
            ${renderCitationBadge(item)}
          </div>
          <h3 class="ph-entry-title">${titleInner}</h3>
          <div class="ph-entry-authors">${escapeHtml(item.authors)} &middot; <em>${escapeHtml(
            item.venue
          )}</em></div>
          ${
            sourcePillsHtml || repoPillsHtml
              ? `<div class="ph-source-strip">${sourcePillsHtml}${repoPillsHtml}</div>`
              : ""
          }
          <div class="ph-entry-body">${item.summary_html}</div>
          ${renderCodeBlock(item.code_sample)}
          ${renderPerfCompare(item.perf)}
          ${renderLineageBox(item)}
        </article>
      `;
    }

    function matchesFilters(item) {
      if (state.era !== "all" && item.era !== state.era) return false;
      if (state.topic !== "all" && item.topic !== state.topic) return false;
      if (state.contract !== "all" && item.contract !== state.contract) return false;
      const q = state.query.trim().toLowerCase();
      if (!q) return true;
      const hay = [
        item.title,
        item.short_label,
        item.authors,
        item.venue,
        String(item.year),
        item.topic_label,
        item.contract_label,
        item.summary_html.replace(/<[^>]+>/g, " "),
        item.code_sample ? item.code_sample.code : "",
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    }

    function renderChronologyTimelineRail(filtered) {
      const firstYear = filtered.length ? filtered[0].year : 1960;
      const lastYear = filtered.length ? filtered[filtered.length - 1].year : 2026;
      let groupsHtml = "";
      for (const era of catalog.eras || []) {
        const eraItems = filtered.filter((it) => it.era === era.id);
        if (!eraItems.length) continue;
        const nodesHtml = eraItems
          .map(
            (it) => `
            <a class="ph-tl-node" href="#entry-${escapeHtml(
              it.id
            )}" data-phr-rail-target="entry-${escapeHtml(
              it.id
            )}" data-phr-rail-year="${escapeHtml(it.year)}" title="${escapeHtml(
              `${it.year} · ${it.title}`
            )}">
              <span class="ph-tl-yr">${escapeHtml(it.year)}</span>
              <span class="ph-tl-lbl">${escapeHtml(it.short_label || it.title)}</span>
            </a>
          `
          )
          .join("");
        groupsHtml += `
          <div class="ph-tl-era-group">
            <a class="ph-tl-era-link" href="#era-${escapeHtml(era.id)}" data-phr-rail-target="era-${escapeHtml(
              era.id
            )}">${escapeHtml(era.years)}</a>
            ${nodesHtml}
          </div>
        `;
      }

      return `
        <nav class="ph-section-rail ph-timeline-rail" id="phr-left-rail" aria-label="Chronological timeline navigation">
          <div class="ph-timeline-hud">
            <div class="ph-timeline-hud-top">
              <span id="phr-hud-year" class="ph-timeline-hud-year">${escapeHtml(firstYear)}</span>
              <span class="ph-timeline-hud-span">${escapeHtml(firstYear)}&ndash;${escapeHtml(lastYear)}</span>
            </div>
            <div class="ph-timeline-hud-bar">
              <div id="phr-hud-fill" class="ph-timeline-hud-fill"></div>
            </div>
          </div>
          <div class="ph-timeline-spine-wrap" id="phr-tl-spine">
            <div class="ph-timeline-spine-bg"></div>
            <div id="phr-tl-fill" class="ph-timeline-spine-fill"></div>
            ${groupsHtml}
          </div>
        </nav>
      `;
    }

    function renderTocRail(headingLabel, groups) {
      const groupsHtml = groups
        .map(
          (grp) => `
          <div class="ph-toc-group">
            ${grp.title ? `<div class="ph-toc-group-title">${escapeHtml(grp.title)}</div>` : ""}
            <ul class="ph-toc-list">
              ${grp.items
                .map(
                  (it) => `
                <li>
                  <a class="ph-toc-link" href="#${escapeHtml(
                    it.targetId
                  )}" data-phr-rail-target="${escapeHtml(it.targetId)}">${escapeHtml(
                    it.label
                  )}</a>
                </li>
              `
                )
                .join("")}
            </ul>
          </div>
        `
        )
        .join("");

      return `
        <nav class="ph-section-rail ph-toc-rail" id="phr-left-rail" aria-label="${escapeHtml(
          headingLabel
        )}">
          <div class="ph-toc-rail-hdr">${escapeHtml(headingLabel)}</div>
          ${groupsHtml}
        </nav>
      `;
    }

    // =========================================================================
    // Interactive Visual Lineage & OpenAlex Citation Graph (Chronology Mode 2)
    // =========================================================================
    const GRAPH_SPLIT_W = 1360;
    const GRAPH_SPLIT_H = 880;
    const GRAPH_FULL_W = 2160;
    const GRAPH_FULL_H = 960;
    const GRAPH_ZOOM_MIN = 0.65;
    const GRAPH_ZOOM_MAX = 2.6;

    function activeGraphDims() {
      const isWideFull = !state.readerOpen && !window.matchMedia("(max-width: 1050px)").matches;
      return isWideFull
        ? { W: GRAPH_FULL_W, H: GRAPH_FULL_H, isWideFull: true }
        : { W: GRAPH_SPLIT_W, H: GRAPH_SPLIT_H, isWideFull: false };
    }

    // Concise node tags for clean overlap-free Lineage Graph labels
    const GRAPH_SHORT_TAGS = {
      erdos60: "Erdos-Renyi",
      bloom70: "Bloom Filter",
      carter79: "Carter-Wegman",
      cichelli80: "Cichelli",
      fks84: "FKS O(1)",
      ebert87: "Ebert Graphs",
      gperf90: "GNU gperf",
      fch90: "FCH Buckets",
      chm92: "CHM 2-Graph",
      mwhc96: "MWHC 3-Graph",
      vcode96: "VCODE JIT",
      multiplyshift97: "MultiplyShift",
      jenkins97: "Jenkins ARX",
      pagh99: "Hash&Displace",
      cuckoo01: "Cuckoo Hash",
      marsaglia03: "Xorshift",
      bloomier04: "Bloomier",
      cmph_bmz05: "BMZ/BDZ/CMPH",
      spatial06: "Spatial PH",
      chd09: "CHD",
      nbperf09: "nbperf",
      murmur3_10: "Murmur3",
      iblt11: "IBLT",
      philox11: "Philox PRNG",
      siphash12: "SipHash",
      city_xxh_wy: "XXH/GxHash",
      peeling14: "XOR Peeling",
      mmph14: "Monotone MPH",
      splitmix14: "SplitMix64",
      cuckoofilter14: "CuckooFilter",
      thorup15: "Thorup/CLHash",
      gov16: "GOV / Sux4J",
      bbhash17: "BBHash",
      othello17: "Othello",
      slabhash18: "SlabHash GPU",
      fastrange19: "FastRange",
      recsplit20: "RecSplit",
      xor_binaryfuse_ribbon: "BinaryFuse",
      warpcore20: "WarpCore/cuco",
      pthash21: "PTHash",
      simdrecsplit23: "SIMDRecSplit",
      sichash_pachash23: "SicHash",
      bght23: "BGHT GPU",
      lemonhash23: "LeMonHash",
      shockhash24: "ShockHash",
      phobic24: "PHOBIC",
      ptrhash25: "PtrHash",
      phast25: "PHast",
      consensus25: "Consensus",
      kperfect_25_26: "k-Perfect",
      vigna_2026: "VFunc/PHastR",
      gpu_jit_2026: "TPDE/WarpSpd",
    };

    function computeLineageGraphLayout() {
      const items = catalog.chronology || [];
      const laneOrder = [
        { id: "graphs", label: "2-Graphs & Order-Preserving", weight: 1.0 },
        { id: "peeling", label: "Hypergraph Peeling & F3", weight: 1.15 },
        { id: "buckets", label: "Bucket-Pilot & Cuckoo MPHFs", weight: 1.45 },
        { id: "splitting", label: "RecSplit, Learned & Sub-2-Bit", weight: 1.15 },
        { id: "retrieval", label: "Static Retrieval & AMQ Filters", weight: 1.0 },
        { id: "mixers", label: "Hash Mixers & Range Reduction", weight: 1.35 },
        { id: "gpu", label: "GPU Hash Tables & MPHFs", weight: 1.0 },
        { id: "codegen", label: "Dynamic Codegen & Micro-JIT", weight: 0.9 },
      ];
      const laneIndex = Object.create(null);
      laneOrder.forEach((l, idx) => {
        laneIndex[l.id] = idx;
      });

      const { W, H, isWideFull } = activeGraphDims();
      const leftPad = isWideFull ? 218 : 194;
      const rightPhCol = isWideFull ? W - 188 : W - 168;
      const topPad = 68;
      const availH = H - topPad - 24;
      const totalWeight = laneOrder.reduce((acc, l) => acc + l.weight, 0);

      let cursorY = topPad;
      const laneBounds = laneOrder.map((l) => {
        const h = (availH * l.weight) / totalWeight;
        const b = { top: cursorY, height: h, mid: cursorY + h * 0.5 };
        cursorY += h;
        return b;
      });

      // Piecewise time scale allocating 38% width to the dense 2020-2026 era
      function yearToX(yr) {
        const span = rightPhCol - leftPad - 64;
        if (yr <= 1990) {
          return leftPad + ((yr - 1960) / 30) * (span * 0.18);
        }
        if (yr <= 2009) {
          return leftPad + span * 0.18 + ((yr - 1990) / 19) * (span * 0.22);
        }
        if (yr <= 2019) {
          return leftPad + span * 0.40 + ((yr - 2009) / 10) * (span * 0.22);
        }
        return leftPad + span * 0.62 + ((yr - 2019) / 7.2) * (span * 0.38);
      }

      function nodeRadius(it) {
        const cinfo = it.citation_info || {};
        if (state.graphSizing === "uniform") return 12;
        if (state.graphSizing === "influence") {
          const deg = (it.built_upon_by || []).length + (it.perfecthash_links || []).length;
          return Math.min(22, 9.5 + deg * 1.9);
        }
        if (cinfo.cited_by_count !== null && cinfo.cited_by_count !== undefined) {
          return Math.min(23, 8.8 + 3.8 * Math.log10(1 + Number(cinfo.cited_by_count)));
        }
        // Milestones with no single count have no citation-based size.
        return 14;
      }

      const byLane = laneOrder.map(() => []);
      for (const it of items) {
        const li = laneIndex[it.topic] !== undefined ? laneIndex[it.topic] : 0;
        byLane[li].push(it);
      }

      const nodes = [];
      const nodeById = Object.create(null);

      byLane.forEach((laneItems, li) => {
        laneItems.sort((a, b) => a.year - b.year);
        const lb = laneBounds[li];
        const placed = [];
        const rows = lb.height >= 120 ? 3 : 2;
        laneItems.forEach((it, idx) => {
          let x = yearToX(it.year);
          const rowSlot = idx % rows;
          const yFrac = rows === 3 ? [-0.27, 0.24, -0.02][rowSlot] : [-0.21, 0.21][rowSlot];
          let y = lb.mid + lb.height * yFrac;
          const r = nodeRadius(it);
          const tag = GRAPH_SHORT_TAGS[it.id] || (it.short_label || it.title).slice(0, 13);
          const lblHalfW = Math.max(r + 6, tag.length * 3.4 + 12);

          for (let pass = 0; pass < 32; pass++) {
            let moved = false;
            for (const p of placed) {
              const dx = x - p.x;
              const dy = y - p.y;
              const minDx = lblHalfW + p.lblHalfW + (isWideFull ? 14 : 8);
              const minDy = r + p.r + 19;
              if (Math.abs(dx) < minDx && Math.abs(dy) < minDy) {
                if (Math.abs(dy) >= 10 && lb.height >= 98) {
                  y = p.y + (dy >= 0 ? minDy : -minDy);
                } else {
                  x = p.x + (dx >= 0 ? minDx * 1.02 : -minDx * 1.02);
                }
                x = Math.max(leftPad + lblHalfW * 0.6, Math.min(rightPhCol - 56, x));
                y = Math.max(lb.top + r + 8, Math.min(lb.top + lb.height - r - 16, y));
                moved = true;
              }
            }
            if (!moved) break;
          }
          const nd = { item: it, id: it.id, x, y, r, laneIdx: li, tag, lblHalfW };
          placed.push(nd);
          nodes.push(nd);
          nodeById[it.id] = nd;
        });
      });

      const phTerminals = (catalog.lineage_terminals || []).map((t) => {
        const lb = laneBounds[t.lane_idx] || laneBounds[0];
        return {
          id: t.id,
          label: t.label,
          sub: t.sub,
          y: lb.mid + (t.y_offset || 0),
          view: t.view,
          targetId: t.target_id,
          parents: t.parents || [],
        };
      });

      return { W, H, leftPad, rightPhCol, topPad, laneBounds, laneOrder, yearToX, nodes, nodeById, phTerminals };
    }

    function renderLineageGraphView() {
      const layout = computeLineageGraphLayout();
      const { W, H, leftPad, rightPhCol, topPad, laneBounds, laneOrder, yearToX, nodes, nodeById, phTerminals } = layout;

      const eraBands = [
        { x1: leftPad - 14, x2: yearToX(1990), label: "1960-1990", alt: false },
        { x1: yearToX(1990), x2: yearToX(2009), label: "1990-2009", alt: true },
        { x1: yearToX(2009), x2: yearToX(2019), label: "2010-2019", alt: false },
        { x1: yearToX(2019), x2: rightPhCol - 24, label: "2020-2026", alt: true },
      ];

      const bandsSvg = eraBands
        .map(
          (b) => `
          <rect class="${b.alt ? "ph-lg-era-band-alt" : "ph-lg-era-band"}" x="${b.x1.toFixed(
            1
          )}" y="${topPad - 30}" width="${Math.max(10, b.x2 - b.x1).toFixed(1)}" height="${
            H - topPad + 14
          }" rx="6"></rect>
          <text class="ph-lg-era-lbl" x="${(b.x1 + 8).toFixed(1)}" y="${topPad - 11}">${escapeHtml(
            b.label
          )}</text>
        `
        )
        .join("");

      const phBandSvg = `
        <rect class="ph-lg-ph-band" x="${rightPhCol - 16}" y="${topPad - 30}" width="${
          W - rightPhCol + 8
        }" height="${H - topPad + 14}" rx="8"></rect>
        <text class="ph-lg-era-lbl" x="${rightPhCol - 6}" y="${topPad - 11}">PerfectHash</text>
      `;

      const lanesSvg = laneOrder
        .map((lane, idx) => {
          const lb = laneBounds[idx];
          return `
            ${
              idx > 0
                ? `<line class="ph-lg-lane-line" x1="${leftPad - 14}" y1="${lb.top.toFixed(
                    1
                  )}" x2="${rightPhCol - 20}" y2="${lb.top.toFixed(1)}"></line>`
                : ""
            }
            <text class="ph-lg-lane-lbl" x="10" y="${lb.mid.toFixed(1)}" dominant-baseline="middle">${escapeHtml(
              lane.label
            )}</text>
          `;
        })
        .join("");

      // Edges between chronology nodes
      const edgesSvgParts = [];
      for (const nd of nodes) {
        for (const pid of nd.item.builds_upon || []) {
          const p = nodeById[pid];
          if (!p) continue;
          const midX = (p.x + nd.x) * 0.5;
          const d = `M ${p.x.toFixed(1)} ${p.y.toFixed(1)} C ${midX.toFixed(1)} ${p.y.toFixed(
            1
          )}, ${midX.toFixed(1)} ${nd.y.toFixed(1)}, ${nd.x.toFixed(1)} ${nd.y.toFixed(1)}`;
          edgesSvgParts.push(
            `<path class="ph-lg-edge" data-edge-from="${escapeHtml(
              p.id
            )}" data-edge-to="${escapeHtml(nd.id)}" d="${d}"></path>`
          );
        }
      }

      // Edges into PerfectHash terminal synthesis blocks
      for (const term of phTerminals) {
        const tx = rightPhCol - 8;
        const ty = term.y;
        for (const pid of term.parents) {
          const p = nodeById[pid];
          if (!p) continue;
          const midX = p.x + (tx - p.x) * 0.58;
          const d = `M ${p.x.toFixed(1)} ${p.y.toFixed(1)} C ${midX.toFixed(1)} ${p.y.toFixed(
            1
          )}, ${midX.toFixed(1)} ${ty.toFixed(1)}, ${tx.toFixed(1)} ${ty.toFixed(1)}`;
          edgesSvgParts.push(
            `<path class="ph-lg-edge ph-lg-edge-ph" data-edge-from="${escapeHtml(
              p.id
            )}" data-edge-ph="${escapeHtml(term.id)}" d="${d}"></path>`
          );
        }
      }

      const qLower = state.graphQuery.trim().toLowerCase();
      const nodesSvg = nodes
        .map((nd) => {
          const it = nd.item;
          const cinfo = it.citation_info || {};
          const isCode = cinfo.kind === "codebase";
          const citeBadge = citationLabel(cinfo, true);
          const topicDim = state.graphTopic !== "all" && it.topic !== state.graphTopic;
          const queryHit =
            qLower &&
            `${it.title} ${it.short_label} ${it.authors} ${it.year}`.toLowerCase().includes(qLower);
          const shortName = nd.tag || (it.short_label || it.title).slice(0, 13);
          const selectedCls = state.graphSelectedId === it.id ? " is-selected" : "";
          const codeCls = isCode ? " is-codebase" : "";
          const hitCls = queryHit ? " is-query-hit" : "";
          const opStyle = topicDim ? ' style="opacity:0.2"' : "";
          return `
            <g class="ph-lg-node${codeCls}${selectedCls}${hitCls}" tabindex="0" role="button" data-lg-node="${escapeHtml(
              it.id
            )}" aria-label="${escapeHtml(
              `${it.year} ${it.short_label || it.title} (${citationLabel(cinfo)})`
            )}" transform="translate(${nd.x.toFixed(1)}, ${nd.y.toFixed(1)})"${opStyle}>
              <circle fill="transparent" r="${(nd.r + 7).toFixed(1)}"></circle>
              <circle class="ph-lg-node-circle" r="${nd.r.toFixed(1)}"></circle>
              <text class="ph-lg-node-cite" text-anchor="middle" dominant-baseline="central">${escapeHtml(
                citeBadge
              )}</text>
              <text class="ph-lg-node-lbl" text-anchor="middle" y="${(nd.r + 12.5).toFixed(
                1
              )}">${escapeHtml(`${shortName} '${String(it.year).slice(-2)}`)}</text>
            </g>
          `;
        })
        .join("");

      const phNodesSvg = phTerminals
        .map(
          (term) => `
          <g class="ph-lg-node ph-lg-node-ph" tabindex="0" role="button" data-lg-ph="${escapeHtml(
            term.id
          )}" data-phr-switch-view="${escapeHtml(term.view)}" data-phr-target="${escapeHtml(
            term.targetId
          )}" transform="translate(${rightPhCol - 6}, ${(term.y - 21).toFixed(1)})">
            <rect class="ph-lg-node-rect" width="154" height="42" rx="8"></rect>
            <text class="ph-lg-node-lbl" x="9" y="17" style="font-weight:800">${escapeHtml(
              term.label
            )}</text>
            <text class="ph-lg-lane-lbl" x="9" y="33" style="font-size:10px">${escapeHtml(
              term.sub
            )}</text>
          </g>
        `
        )
        .join("");

      const selItem = state.graphSelectedId ? entriesById[state.graphSelectedId] : null;
      const inspectorHtml = renderGraphInspectorInner(selItem);

      const topicOpts = (catalog.topics || [])
        .map(
          (t) =>
            `<option value="${escapeHtml(t.id)}" ${
              state.graphTopic === t.id ? "selected" : ""
            }>${escapeHtml(t.label)}</option>`
        )
        .join("");

      return `
        <div class="ph-lineage-graph-wrap" id="phr-lineage-graph">
          <div class="ph-lg-toolbar">
            <div class="ph-lg-controls">
              <input type="search" id="phr-lg-search" class="ph-lg-search" placeholder="Highlight paper, author, or year..." value="${escapeHtml(
                state.graphQuery
              )}" aria-label="Highlight nodes in lineage graph" />
              <select id="phr-lg-topic" class="ph-lg-select" aria-label="Filter graph by topic">
                ${topicOpts}
              </select>
              <select id="phr-lg-sizing" class="ph-lg-select" aria-label="Node circle sizing metric">
                <option value="citations" ${
                  state.graphSizing === "citations" ? "selected" : ""
                }>Node Size: OpenAlex Citations (log)</option>
                <option value="influence" ${
                  state.graphSizing === "influence" ? "selected" : ""
                }>Node Size: In-Corpus Downstream Degree</option>
                <option value="uniform" ${
                  state.graphSizing === "uniform" ? "selected" : ""
                }>Node Size: Uniform</option>
              </select>
            </div>
            <div class="ph-lg-zoom-group">
              <button type="button" class="ph-reader-btn" data-lg-zoom="out" title="Zoom out">&minus;</button>
              <button type="button" class="ph-reader-btn" data-lg-zoom="reset" title="Reset pan and zoom">Fit 100%</button>
              <button type="button" class="ph-reader-btn" data-lg-zoom="in" title="Zoom in">+</button>
            </div>
          </div>
          <div class="ph-lg-legend">
            <span class="ph-lg-legend-item"><span class="ph-lg-swatch" style="background:#f59e0b"></span>&larr; Upstream Ancestors (Builds upon)</span>
            <span class="ph-lg-legend-item"><span class="ph-lg-swatch" style="background:var(--phr-accent)"></span>Hovered / Selected Milestone</span>
            <span class="ph-lg-legend-item"><span class="ph-lg-swatch" style="background:var(--phr-highlight)"></span>Built upon by &rarr; &amp; PerfectHash Subsystems</span>
            <span class="ph-lg-legend-item"><strong>Click any node</strong> to open its PDF or Code Exhibit in the right-hand viewer &middot; Drag to pan, <code>Ctrl</code>+wheel or <code>+</code>/<code>&minus;</code> to zoom</span>
            <span class="ph-lg-legend-item">Citations: <span role="button" tabindex="0" class="ph-term-tip" data-ph-tip="openalex-citations" aria-expanded="false">${escapeHtml(
              catalog.citation_snapshot_label || "OpenAlex · Dec 2026"
            )}</span></span>
          </div>
          <div class="ph-lg-inspector" id="phr-lg-inspector">
            ${inspectorHtml}
          </div>
          <div class="ph-lg-canvas" id="phr-lg-canvas">
            <svg class="ph-lg-svg" id="phr-lg-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">
              <g id="phr-lg-viewport" transform="translate(${state.graphPanX}, ${state.graphPanY}) scale(${state.graphZoom})">
                ${bandsSvg}
                ${phBandSvg}
                ${lanesSvg}
                <g class="ph-lg-edges-layer">${edgesSvgParts.join("")}</g>
                <g class="ph-lg-nodes-layer">${nodesSvg}${phNodesSvg}</g>
              </g>
            </svg>
          </div>
        </div>
      `;
    }

    function renderGraphInspectorInner(item) {
      if (!item) {
        return `
          <div class="ph-lg-insp-main">
            <div class="ph-lg-insp-title">Hover any node to trace its full lineage tree &middot; Click any node to open its PDF / Code Exhibit</div>
            <div class="ph-lg-insp-meta">Circles show OpenAlex citations. Open the timeline card for individual sources (src) and editions (Ed.).</div>
          </div>
        `;
      }
      const cinfo = item.citation_info || {};
      const citeText = citationLabel(cinfo);
      const upCount = (item.builds_upon || []).length;
      const downCount = (item.built_upon_by || []).length;
      const primary = primaryTargetForEntry(item);
      const openBtn = primary
        ? `<a class="ph-source-pill" href="${escapeHtml(
            primary.href
          )}" data-source="1" ${
            primary.paperId
              ? `data-source-id="${escapeHtml(primary.paperId)}" data-page="${primary.page}"`
              : `data-exhibit-id="${escapeHtml(primary.exhibitId)}"`
          } data-source-label="${escapeHtml(primary.label)}">${
            primary.paperId ? "Open PDF in Viewer" : "Open Code Exhibit"
          }</a>`
        : "";
      const doiBtn = cinfo.doi
        ? `<a class="ph-repo-pill" href="${escapeHtml(
            cinfo.doi
          )}" target="_blank" rel="noopener noreferrer">DOI &nearr;</a>`
        : "";
      return `
        <div class="ph-lg-insp-main">
          <div class="ph-lg-insp-title">${escapeHtml(item.year)} &middot; ${escapeHtml(
            item.title
          )}</div>
          <div class="ph-lg-insp-meta"><strong>${escapeHtml(
            citeText
          )}</strong> &middot; ${escapeHtml(item.authors)} &middot; ${upCount} direct parent${upCount === 1 ? "" : "s"} &middot; ${downCount} direct descendant${
            downCount === 1 ? "" : "s"
          }</div>
        </div>
        <div class="ph-lg-insp-actions">
          ${openBtn}
          <button type="button" class="ph-reader-btn" data-lg-jump-card="${escapeHtml(
            item.id
          )}">Read Timeline Card</button>
          ${doiBtn}
        </div>
      `;
    }

    function renderChronologyView() {
      if (state.chronMode === "graph") {
        return renderLineageGraphView();
      }

      const filtered = (catalog.chronology || []).filter(matchesFilters);
      const total = (catalog.chronology || []).length;

      const eraPills = [
        { id: "all", label: "All Eras (1960–2026)" },
        ...(catalog.eras || []).map((e) => ({ id: e.id, label: e.pill_label })),
      ]
        .map(
          (e) =>
            `<button type="button" class="ph-filter-pill" data-phr-era="${escapeHtml(
              e.id
            )}" aria-pressed="${state.era === e.id}">${escapeHtml(e.label)}</button>`
        )
        .join("");

      const topicPills = (catalog.topics || [])
        .map(
          (t) =>
            `<button type="button" class="ph-filter-pill" data-phr-topic="${escapeHtml(
              t.id
            )}" aria-pressed="${state.topic === t.id}">${escapeHtml(t.label)}</button>`
        )
        .join("");

      const contractPills = (catalog.contracts || [])
        .map(
          (c) =>
            `<button type="button" class="ph-filter-pill" data-phr-contract="${escapeHtml(
              c.id
            )}" aria-pressed="${state.contract === c.id}">${escapeHtml(c.label)}</button>`
        )
        .join("");

      let sectionsHtml = "";
      if (!filtered.length) {
        sectionsHtml = `<div class="ph-entry-card"><p>No milestones match your current filter. <button type="button" class="ph-reader-btn" data-phr-reset-filters>Reset filters</button></p></div>`;
      } else {
        for (const era of catalog.eras || []) {
          const eraItems = filtered.filter((it) => it.era === era.id);
          if (!eraItems.length) continue;
          sectionsHtml += `
            <section class="ph-era-section" id="era-${escapeHtml(
              era.id
            )}" data-phr-spy-id="era-${escapeHtml(era.id)}">
              <header class="ph-era-header">
                <div class="ph-era-years">${escapeHtml(era.years)}</div>
                <h2 class="ph-era-title">${escapeHtml(era.title)}</h2>
                <p class="ph-era-desc">${era.description_html}</p>
              </header>
              <div class="ph-entry-list">
                ${eraItems.map(renderChronologyCard).join("")}
              </div>
            </section>
          `;
        }
      }

      return `
        <div class="ph-section-layout">
          ${renderChronologyTimelineRail(filtered)}
          <div class="ph-section-main" id="phr-main-col">
            <div class="ph-filter-panel">
              <div class="ph-filter-top">
                <input type="search" id="phr-search" class="ph-search-input" placeholder="Filter papers, authors, hash functions, repos, or techniques (e.g., XOR trick, CMPH, PtrHash, SplitMix64, Gaussian)..." value="${escapeHtml(
                  state.query
                )}" aria-label="Filter research milestones" />
                <span class="ph-filter-count">Showing ${filtered.length} of ${total} milestones</span>
                ${
                  state.era !== "all" ||
                  state.topic !== "all" ||
                  state.contract !== "all" ||
                  state.query.trim()
                    ? `<button type="button" class="ph-reader-btn" data-phr-reset-filters>Reset</button>`
                    : ""
                }
              </div>
              <div class="ph-filter-row"><span class="ph-filter-lbl">Era:</span>${eraPills}</div>
              <div class="ph-filter-row"><span class="ph-filter-lbl">Topic:</span>${topicPills}</div>
              <div class="ph-filter-row"><span class="ph-filter-lbl">Task:</span>${contractPills}</div>
            </div>
            ${sectionsHtml}
          </div>
        </div>
      `;
    }

    // =========================================================================
    // Section 2: Multi-Dimensional Heat-Mapped Sortable SOTA Benchmark Explorer
    // =========================================================================
    function renderSotaBenchmarkExplorer() {
      if (!sotaCats.length) return "";
      const activeCat =
        sotaCats.find((c) => c.id === state.sotaCatId) || sotaCats[0];
      const cols = activeCat.columns || [];
      const bpkCol = cols.find((c) => c.key === "bpk");
      const runCols = cols.filter((c) => c.key !== "bpk");

      // Ensure sotaMachine & sotaSortKey are valid for the active category
      const validMachineIds = new Set(["all", ...(activeCat.machines || []).map((m) => m.id)]);
      const activeMachine = validMachineIds.has(state.sotaMachine) ? state.sotaMachine : "all";
      const validSortKeys = new Set(cols.map((c) => c.key));
      const sortKey = validSortKeys.has(state.sotaSortKey)
        ? state.sotaSortKey
        : (runCols[0] && runCols[0].key) || "bpk";
      const sortColMeta = cols.find((c) => c.key === sortKey) || cols[0];

      const machineRows = activeCat.systems.map((sys) => ({
        ...sys,
        runs: sys.runs.filter((run) => activeMachine === "all" || run.machine_id === activeMachine),
      })).filter((sys) => sys.runs.length);
      const cases = new Set(machineRows.map((sys) => sys.runs[0].case_label));
      state.sotaMachine = activeMachine;
      if (!cases.has(state.sotaCase)) state.sotaCase = "all";
      const systems = machineRows.filter(
        (sys) => state.sotaCase === "all" || sys.runs[0].case_label === state.sotaCase
      );
      const rowCount = systems.reduce((n, sys) => n + sys.runs.length, 0);

      // Build, setup and export rates can cover different phases even in a
      // matched probe workload. Keep their heat scales separate.
      function peerKey(run, key) {
        const boundary = key === "build_mkeys_s" ? run.build_boundary : "";
        return [run.machine_id, run.case_label, boundary, key].join("::");
      }

      const peerPool = Object.create(null);
      for (const sys of systems) {
        for (const run of sys.runs) {
          for (const col of cols) {
            const value = col.key === "bpk" ? sys.bpk : run[col.key];
            if (Number.isFinite(value)) {
              (peerPool[peerKey(run, col.key)] ??= []).push(value);
            }
          }
        }
      }

      function evalHeat(val, values, better) {
        if (val === null || val === undefined || !values || values.length < 2) {
          return { style: "", isBest: false };
        }
        const logs = values.map((x) => Math.log(Math.max(1e-6, x)));
        const minL = Math.min(...logs);
        const maxL = Math.max(...logs);
        if (maxL - minL < 1e-9) {
          return { style: "", isBest: false };
        }
        const curL = Math.log(Math.max(1e-6, val));
        const rawRatio = (curL - minL) / (maxL - minL);
        const normT = better === "higher" ? 1 - rawRatio : rawRatio;
        const bestTarget = better === "higher" ? Math.max(...values) : Math.min(...values);
        const isBest = Math.abs(val - bestTarget) <= Math.abs(bestTarget) * 1e-5;
        return {
          style: computePastelHeatStyle(normT),
          isBest,
        };
      }

      function renderNumCell(val, colMeta, run) {
        const name = escapeHtml(`${colMeta.label} (${colMeta.unit})`);
        if (val == null) {
          return `<td class="num ph-na-cell" data-name="${name}">n/a</td>`;
        }
        const peers = peerPool[peerKey(run, colMeta.key)];
        const { style, isBest } = evalHeat(val, peers, colMeta.better);
        const formatted = Number(val).toFixed(colMeta.decimals ?? 2);
        return `<td class="num ph-heat-cell ${isBest ? "is-best-cell" : ""}" data-name="${name}" style="${style}">${
          isBest ? '<span class="ph-best-star" aria-label="Best among peers">&#9733;</span>' : ""
        }${escapeHtml(formatted)}</td>`;
      }

      const catTabsHtml = sotaCats
        .map(
          (c) =>
            `<button type="button" class="ph-filter-pill" data-phr-sota-cat="${escapeHtml(
              c.id
            )}" aria-pressed="${c.id === activeCat.id}">${escapeHtml(c.tab_label)}</button>`
        )
        .join("");

      function option(value, label, current) {
        return `<option value="${escapeHtml(value)}"${value === current ? " selected" : ""}>${escapeHtml(label)}</option>`;
      }
      const hwOptions = [
        option("all", "All hardware", activeMachine),
        ...activeCat.machines.map((m) => option(m.id, m.label, activeMachine)),
      ].join("");
      const caseOptions = [
        option("all", "All workloads", state.sotaCase),
        ...[...cases].sort().map((c) => option(c, c, state.sotaCase)),
      ].join("");
      const sample = state.sotaCase === "all" ? null : systems[0]?.runs[0];
      const protocol = sample?.protocol === "dictionary" && sample.output === "index"
        ? "dictionary_index" : sample?.protocol;
      const protocolText = activeCat.protocols?.[protocol];

      const highlightsHtml = (activeCat.highlights || [])
        .map(
          (h) =>
            `<span class="ph-sota-hl-chip"><span class="ph-sota-hl-axis">${escapeHtml(
              h.axis
            )}:</span> ${escapeHtml(h.winner)}</span>`
        )
        .join("");

      function renderSortableTh(col) {
        const isSorted = sortKey === col.key;
        const arrow = isSorted
          ? state.sotaSortDir === "asc"
            ? "&#9650;"
            : "&#9660;"
          : "&#8693;";
        const dirHint = col.better === "higher" ? "higher is faster" : "lower is better";
        const dirShort = col.better === "higher" ? "&uarr;" : "&darr;";
        return `
          <th class="num">
            <div class="ph-th-inner">
              <button type="button" class="ph-sort-btn ${
                isSorted ? "is-sorted" : ""
              }" data-phr-sota-sort="${escapeHtml(col.key)}" data-phr-better="${escapeHtml(
                col.better
              )}" title="Sort by ${escapeHtml(col.label)} (${dirHint})">
                <span class="ph-sort-lbl">${escapeHtml(col.label)} <span>${arrow}</span></span>
                <span class="ph-sort-unit">${escapeHtml(col.unit)} ${dirShort}</span>
              </button>
              <span role="button" tabindex="0" class="ph-th-tip ph-term-tip" data-ph-tip="${escapeHtml(
                col.tip
              )}" aria-expanded="false" aria-label="Explain ${escapeHtml(col.label)}">?</span>
            </div>
          </th>
        `;
      }

      function compareNums(a, b) {
        const aMissing = a === null || a === undefined || Number.isNaN(a);
        const bMissing = b === null || b === undefined || Number.isNaN(b);
        if (aMissing && bMissing) return 0;
        if (aMissing) return 1;
        if (bMissing) return -1;
        return state.sotaSortDir === "asc" ? a - b : b - a;
      }

      const useGrouped = state.sotaGroupMode === "grouped" && activeMachine === "all";
      const groups = useGrouped ? systems : systems.flatMap((sys) =>
        sys.runs.map((run) => ({ ...sys, runs: [run] }))
      );
      const ranked = groups.map((sys) => {
        const values = sys.runs.map((run) => sortKey === "bpk" ? sys.bpk : run[sortKey])
          .filter(Number.isFinite).sort((a, b) => a - b);
        const mid = Math.floor(values.length / 2);
        const median = values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
        return { sys, median };
      });
      ranked.sort((a, b) => compareNums(a.median, b.median));

      const tbodyHtml = ranked.map(({ sys }) => {
        const systemCell = `
          <td rowspan="${sys.runs.length}" class="ph-sota-sys-cell ${sys.is_perfecthash ? "is-ph-sys" : ""}">
            <div class="ph-sota-sys-name">${sys.system_html}</div>
            <div class="ph-sota-sys-sub">${escapeHtml(sys.subtitle)}</div>
            ${sys.notes_html ? `<div class="ph-sota-sys-note">${sys.notes_html}</div>` : ""}
          </td>`;
        return sys.runs.map((run, i) => {
          const affinity = run.pinned === false ? " · unpinned"
            : run.pinned && run.environment?.includes("WSL2") ? " · guest pin" : "";
          const revision = run.source_commit
            ? `<span class="ph-sota-revision" title="${escapeHtml(run.source_commit)}">${escapeHtml(run.source_commit_scope || "Source")} ${escapeHtml(run.source_commit.slice(0, 8))}</span>`
            : "";
          return `
            <tr class="${i === sys.runs.length - 1 ? "ph-sota-group-end" : ""}">
              ${i === 0 ? systemCell : ""}
              <td class="ph-sota-hw-cell">
                ${i ? `<span class="ph-sota-continuation" aria-hidden="true">${sys.system_html} · ${escapeHtml(run.case_label)}</span>` : ""}
                ${escapeHtml(run.machine_label + affinity)}${revision}
              </td>
              ${bpkCol ? renderNumCell(sys.bpk, bpkCol, run) : ""}
              ${runCols.map((c) => renderNumCell(run[c.key], c, run)).join("")}
            </tr>`;
        }).join("");
      }).join("");

      return `
        <section class="ph-sota-matrix-wrap" id="sota-cross-hardware-matrix" data-phr-spy-id="sota-cross-hardware-matrix">
          <div class="ph-sota-matrix-hdr">
            <div class="ph-sota-hdr-top">
              <h2 class="ph-sota-matrix-title">Cross-Hardware SOTA Benchmark Explorer</h2>
              <span class="ph-sota-matrix-sub" aria-live="polite">${rowCount} rows · Sorted by ${useGrouped ? "median " : ""}<strong>${escapeHtml(
                sortColMeta ? sortColMeta.label : "Batch"
              )}</strong></span>
            </div>
            <div class="ph-sota-cat-tabs" role="tablist" aria-label="Benchmark task categories">
              ${catTabsHtml}
            </div>
          </div>
          <div class="ph-sota-takeaway">
            <div class="ph-sota-takeaway-q">${activeCat.question_html}</div>
            <div class="ph-sota-takeaway-body">${activeCat.takeaway_html}</div>
            <div class="ph-sota-highlights">${highlightsHtml}</div>
            <div class="ph-sota-method">${activeCat.method_html}</div>
          </div>
          <div class="ph-sota-controls-bar">
            <div class="ph-sota-selectors">
              <label>Hardware<select data-phr-sota-hw>${hwOptions}</select></label>
              <label>Workload<select data-phr-sota-case>${caseOptions}</select></label>
            </div>
            ${protocolText ? `<div class="ph-sota-protocol">${escapeHtml(protocolText)}</div>` : ""}
            ${activeMachine === "all" ? `
            <div class="ph-sota-ctrl-group">
              <span class="ph-filter-lbl">Rows:</span>
              <button type="button" class="ph-filter-pill" data-phr-sota-layout="grouped" aria-pressed="${
                state.sotaGroupMode === "grouped"
              }">Machine Subrows</button>
              <button type="button" class="ph-filter-pill" data-phr-sota-layout="flat" aria-pressed="${
                state.sotaGroupMode === "flat"
              }">Flat Sortable</button>
            </div>` : ""}
            <span class="ph-heat-legend">
              <span class="ph-heat-bar"></span>
              <span>Best to worst on the same hardware and workload</span>
            </span>
          </div>
          <div class="ph-sota-table-scroll" role="region" aria-label="Benchmark results" tabindex="0">
            <table class="ph-sota-table">
              <thead>
                <tr>
                  <th>
                    <div class="ph-th-inner">
                      <span>System / Implementation</span>
                      <span role="button" tabindex="0" class="ph-th-tip ph-term-tip" data-ph-tip="col-system" aria-expanded="false" aria-label="Explain System column">?</span>
                    </div>
                  </th>
                  <th>
                    <div class="ph-th-inner">
                      <span>Hardware</span>
                      <span role="button" tabindex="0" class="ph-th-tip ph-term-tip" data-ph-tip="col-hardware" aria-expanded="false" aria-label="Explain Hardware column">?</span>
                    </div>
                  </th>
                  ${bpkCol ? renderSortableTh(bpkCol) : ""}
                  ${runCols.map(renderSortableTh).join("")}
                </tr>
              </thead>
              <tbody>${tbodyHtml}</tbody>
            </table>
          </div>
        </section>
      `;
    }

    function renderFoundationsView() {
      const pillars = catalog.foundations || [];
      const tocGroups = [
        {
          title: "Primer & Benchmarks",
          items: [
            { targetId: "lookup-tasks-explained", label: "Lookup Tasks Explained" },
            { targetId: "sota-cross-hardware-matrix", label: "SOTA Benchmark Table" },
          ],
        },
        {
          title: "Core Foundations",
          items: pillars.map((p) => ({
            targetId: `foundation-${p.id}`,
            label: p.toc_label || p.title,
          })),
        },
      ];

      const pillarPills = [{ id: "all", pillar_tag: "All Pillars" }, ...pillars]
        .map(
          (item) =>
            `<button type="button" class="ph-filter-pill" data-phr-pillar="${escapeHtml(
              item.id
            )}" aria-pressed="${item.id === state.pillar}">${escapeHtml(item.pillar_tag)}</button>`
        )
        .join("");

      const cards = pillars
        .filter((item) => state.pillar === "all" || state.pillar === item.id)
        .map((pillar) => {
          const cites = (pillar.citations || []).map(renderSourcePill).join("");
          const repos = (pillar.links || [])
            .map(
              (l) =>
                `<a class="ph-repo-pill" href="${escapeHtml(l.href)}" ${
                  l.external ? 'target="_blank" rel="noopener noreferrer"' : ""
                }>${escapeHtml(l.label)}${l.external ? " &nearr;" : " &rarr;"}</a>`
            )
            .join("");
          return `
            <article class="ph-entry-card is-foundation-card" id="foundation-${escapeHtml(
              pillar.id
            )}" data-phr-spy-id="foundation-${escapeHtml(pillar.id)}">
              <div class="ph-entry-top">
                <div class="ph-entry-year-row">
                  <span class="ph-year-badge">${escapeHtml(pillar.pillar_tag)}</span>
                  <span class="ph-cat-chip">${escapeHtml(pillar.subsystem)}</span>
                </div>
              </div>
              <h3 class="ph-entry-title">${escapeHtml(pillar.title)}</h3>
              ${
                cites || repos
                  ? `<div class="ph-source-strip">${cites}${repos}</div>`
                  : ""
              }
              <div class="ph-entry-body">${pillar.body_html}</div>
              ${renderCodeBlock(pillar.code_sample)}
              ${renderPerfCompare(pillar.perf)}
            </article>
          `;
        })
        .join("");

      return `
        <div class="ph-section-layout">
          ${renderTocRail("On This Section", tocGroups)}
          <div class="ph-section-main" id="phr-main-col">
            ${catalog.foundations_primer_html || ""}
            ${renderSotaBenchmarkExplorer()}
            <div class="ph-filter-panel">
              <div class="ph-filter-row" role="group" aria-label="Filter by foundation pillar">
                <span class="ph-filter-lbl">Pillar:</span>
                ${pillarPills}
              </div>
            </div>
            <div class="ph-entry-list">${cards}</div>
          </div>
        </div>
      `;
    }

    // =========================================================================
    // Section 3: Novel Contributions (Algorithmic vs. Systems & Silicon)
    // =========================================================================
    function renderNovelCard(item) {
      const cites = (item.closest_prior_citations || [])
        .map(renderSourcePill)
        .join("");
      const codeLinks = (item.source_links || [])
        .map(
          (l) =>
            `<a class="ph-repo-pill" href="${escapeHtml(
              l.url
            )}" target="_blank" rel="noopener noreferrer">${escapeHtml(
              l.label
            )} &nearr;</a>`
        )
        .join("");
      const isEng = item.category_id === "engineering";
      return `
        <article class="ph-entry-card ${
          isEng ? "is-novel-eng-card" : "is-novel-card"
        }" id="novel-${escapeHtml(item.id)}" data-phr-spy-id="novel-${escapeHtml(
          item.id
        )}">
          <div class="ph-entry-top">
            <div class="ph-entry-year-row">
              <span class="ph-novel-badge ${
                isEng ? "ph-novel-badge-eng" : ""
              }">${escapeHtml(item.badge || "First-Party Novel Technique")}</span>
              <span class="ph-cat-chip">${escapeHtml(item.area)}</span>
            </div>
          </div>
          <h3 class="ph-entry-title">${escapeHtml(item.title)}</h3>
          ${
            cites || codeLinks
              ? `<div class="ph-source-strip">${cites}${codeLinks}</div>`
              : ""
          }
          <div class="ph-entry-body">${item.body_html}</div>
          ${renderCodeBlock(item.code_sample)}
          ${renderPerfCompare(item.impact, [
            "Failure / Prior Baseline",
            "Mechanism Effect",
            "Measured PerfectHash Result",
          ])}
        </article>
      `;
    }

    function renderNovelView() {
      const cats = catalog.novel_categories || [];
      const allItems = catalog.novel || [];
      const visibleCats = cats.filter(
        (c) => state.novelCatFilter === "all" || c.id === state.novelCatFilter
      );

      const tocGroups = visibleCats.map((cat) => ({
        title: cat.toc_group || cat.title,
        items: allItems
          .filter((it) => it.category_id === cat.id)
          .map((it) => ({
            targetId: `novel-${it.id}`,
            label: it.toc_label || it.title,
          })),
      }));

      const catFilterPills = [
        { id: "all", label: `All Contributions (${allItems.length})` },
        ...cats.map((c) => ({
          id: c.id,
          label: `${c.toc_group || c.title} (${
            allItems.filter((it) => it.category_id === c.id).length
          })`,
        })),
      ]
        .map(
          (p) =>
            `<button type="button" class="ph-filter-pill" data-phr-novel-cat="${escapeHtml(
              p.id
            )}" aria-pressed="${state.novelCatFilter === p.id}">${escapeHtml(
              p.label
            )}</button>`
        )
        .join("");

      const sectionsHtml = visibleCats
        .map((cat) => {
          const catItems = allItems.filter((it) => it.category_id === cat.id);
          return `
            <section class="ph-novel-cat-section" id="novel-cat-${escapeHtml(cat.id)}">
              <header class="ph-era-header ${
                cat.id === "algorithmic" ? "ph-novel-cat-header" : ""
              }">
                <div class="ph-era-years">${escapeHtml(cat.eyebrow)}</div>
                <h2 class="ph-era-title">${escapeHtml(cat.title)}</h2>
                <p class="ph-era-desc">${cat.description_html}</p>
              </header>
              <div class="ph-entry-list">
                ${catItems.map(renderNovelCard).join("")}
              </div>
            </section>
          `;
        })
        .join("");

      return `
        <div class="ph-section-layout">
          ${renderTocRail("Contributions", tocGroups)}
          <div class="ph-section-main" id="phr-main-col">
            <div class="ph-filter-panel">
              <div class="ph-filter-row">
                <span class="ph-filter-lbl">Category:</span>
                ${catFilterPills}
              </div>
            </div>
            ${sectionsHtml}
          </div>
        </div>
      `;
    }

    // =========================================================================
    // Section 4: Engineering Boundaries & Where Current SOTA Wins
    // =========================================================================
    function renderBoundariesView() {
      const items = catalog.boundaries || [];
      const tocGroups = [
        {
          title: "Where SOTA Wins",
          items: items.map((b) => ({
            targetId: `boundary-${b.id}`,
            label: b.toc_label || b.title,
          })),
        },
      ];

      const cards = items
        .map((bnd) => {
          const cites = (bnd.citations || []).map(renderSourcePill).join("");
          const links = (bnd.links || [])
            .map(
              (l) =>
                `<a class="ph-repo-pill" href="${escapeHtml(l.href)}" ${
                  l.external ? 'target="_blank" rel="noopener noreferrer"' : ""
                }>${escapeHtml(l.label)}${l.external ? " &nearr;" : " &rarr;"}</a>`
            )
            .join("");
          return `
            <article class="ph-entry-card is-boundary-card" id="boundary-${escapeHtml(
              bnd.id
            )}" data-phr-spy-id="boundary-${escapeHtml(bnd.id)}">
              <div class="ph-entry-top">
                <div class="ph-entry-year-row">
                  <span class="ph-boundary-badge">${escapeHtml(bnd.boundary_tag)}</span>
                  <span class="ph-winner-chip">${escapeHtml(bnd.winner_label)}</span>
                </div>
              </div>
              <h3 class="ph-entry-title">${escapeHtml(bnd.title)}</h3>
              ${
                cites || links
                  ? `<div class="ph-source-strip">${cites}${links}</div>`
                  : ""
              }
              <div class="ph-entry-body">${bnd.body_html}</div>
              ${renderCodeBlock(bnd.code_sample)}
              ${renderPerfCompare(bnd.perf, [
                "Workload Regime",
                "Why Current SOTA Wins Here",
                "Advisor Recommendation",
              ])}
            </article>
          `;
        })
        .join("");

      return `
        <div class="ph-section-layout" id="section-boundaries">
          ${renderTocRail("On This Section", tocGroups)}
          <div class="ph-section-main" id="phr-main-col">
            <div class="ph-entry-list">${cards}</div>
          </div>
        </div>
      `;
    }

    function getActiveHeaderSpec() {
      const headers = catalog.section_headers || {};
      return (
        headers[state.view] || {
          eyebrow: "PerfectHash Research",
          title: "Research, Lineage & Novel Contributions",
          subtitle_html: catalog.hero_subtitle_html || "",
        }
      );
    }

    function renderHeroInnerHtml() {
      const spec = getActiveHeaderSpec();
      return `
        <div class="ph-research-eyebrow">${escapeHtml(spec.eyebrow)}</div>
        <h1 class="ph-research-title">${escapeHtml(spec.title)}</h1>
        <p class="ph-research-subtitle">${spec.subtitle_html}</p>
      `;
    }

    function renderActiveViewHtml() {
      if (state.view === "foundations") return renderFoundationsView();
      if (state.view === "novel") return renderNovelView();
      if (state.view === "boundaries") return renderBoundariesView();
      return renderChronologyView();
    }

    // Build shell once so the right-hand PDF.js iframe is NEVER destroyed when
    // toggling sections, chronology modes, or filters on the left!
    host.innerHTML = `
      <div class="ph-subnav-stack" id="phr-subnav-stack">
        <nav class="ph-subnav-bar" aria-label="Research sections">
          <div class="ph-subnav-links" role="tablist" aria-label="Research views">
            <button type="button" role="tab" class="ph-subnav-link" data-phr-view="chronology" aria-selected="${
              state.view === "chronology"
            }">
              <span>Chronological Progression</span>
              <span class="ph-subnav-count">${(catalog.chronology || []).length}</span>
            </button>
            <button type="button" role="tab" class="ph-subnav-link" data-phr-view="foundations" aria-selected="${
              state.view === "foundations"
            }">
              <span>What We Build Upon</span>
              <span class="ph-subnav-count">${(catalog.foundations || []).length}</span>
            </button>
            <button type="button" role="tab" class="ph-subnav-link" data-phr-view="novel" aria-selected="${
              state.view === "novel"
            }">
              <span>Novel Contributions</span>
              <span class="ph-subnav-count">${(catalog.novel || []).length}</span>
            </button>
            <button type="button" role="tab" class="ph-subnav-link" data-phr-view="boundaries" aria-selected="${
              state.view === "boundaries"
            }">
              <span>Boundaries &amp; SOTA Wins</span>
              <span class="ph-subnav-count">${(catalog.boundaries || []).length}</span>
            </button>
          </div>
          <div class="ph-subnav-right">
            <button type="button" id="phr-reopen" class="ph-subnav-reader-btn" ${
              startWithPrimedReader ? "hidden" : ""
            }>Show Inline Viewer</button>
          </div>
        </nav>

        <div class="ph-tertiary-bar" id="phr-tertiary-bar" ${
          state.view === "chronology" ? "" : "hidden"
        }>
          <div class="ph-tertiary-links" role="group" aria-label="Chronology display mode">
            <span class="ph-tertiary-lbl">View Mode:</span>
            <button type="button" class="ph-tertiary-link" data-phr-chron-mode="timeline" aria-pressed="${
              state.chronMode === "timeline"
            }">Milestone Timeline</button>
            <button type="button" class="ph-tertiary-link" data-phr-chron-mode="graph" aria-pressed="${
              state.chronMode === "graph"
            }">Lineage &amp; Citation Graph</button>
          </div>
          <div class="ph-tertiary-meta">${Object.keys(papersById).length} Primary PDFs &middot; ${escapeHtml(
            catalog.citation_snapshot_label || "OpenAlex · Dec 2026"
          )}</div>
        </div>
      </div>

      <div class="ph-research-workspace${
        startWithPrimedReader ? "" : " is-reader-closed"
      }" id="phr-workspace">
        <div class="ph-research-left" id="phr-left">
          <header class="ph-research-hero" id="phr-hero">
            ${renderHeroInnerHtml()}
          </header>

          ${agentCalloutHtml}

          <div class="ph-reader-tip-callout ph-mobile-reader-tip" role="note">
            <strong>Inline Reader Available:</strong> Tap any underlined paper title, <code>Read PDF</code> badge, page citation, or <code>Code Exhibit</code> pill to open the viewer right on this page.
          </div>

          <div id="phr-view-body">${renderActiveViewHtml()}</div>
        </div>

        <div id="phr-resizer" class="ph-reader-resizer" role="separator" tabindex="0" aria-label="Resize inline document reader" aria-orientation="vertical" aria-controls="ph-source-reader" aria-valuemin="26" aria-valuemax="70" aria-valuenow="45" title="Drag to resize; Left/Right arrows adjust width; Home resets to 45%"></div>

        <section id="ph-source-reader" class="ph-source-reader" role="complementary" aria-label="Inline document and source viewer" ${
          startWithPrimedReader ? "" : "hidden"
        }>
          <div class="ph-reader-toolbar">
            <div class="ph-reader-heading">
              <span id="phr-reader-eyebrow" class="ph-reader-eyebrow">Inline Paper &amp; Code Viewer</span>
              <span id="phr-reader-label" class="ph-reader-title" aria-live="polite">Ready &middot; select a paper, page citation, graph node, or code exhibit</span>
            </div>
            <div class="ph-reader-actions">
              <a id="phr-open-sep" class="ph-reader-link-btn" target="_blank" rel="noopener noreferrer" hidden>Open separately &nearr;</a>
              <a id="phr-download-pdf" class="ph-reader-link-btn" download hidden>Download PDF</a>
              <button type="button" id="phr-copy-link" class="ph-reader-btn" hidden>Copy link</button>
              <button type="button" id="phr-close-reader" class="ph-reader-btn ph-reader-btn-close" aria-label="Hide inline document reader">Hide viewer</button>
            </div>
          </div>
          <div id="phr-status-row" class="ph-reader-status-row" hidden>
            <span id="phr-status-msg" role="status" aria-live="polite"></span>
            <input id="phr-copy-fallback" class="ph-reader-copy-fallback" type="text" readonly hidden aria-label="Source link" />
          </div>
          <div class="ph-reader-frame-wrap">
            <div id="phr-empty-state" class="ph-reader-empty">
              <div class="ph-reader-empty-card">
                <div class="ph-reader-empty-icon" aria-hidden="true">
                  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="3" y="4" width="18" height="16" rx="2.5"></rect>
                    <line x1="12" y1="4" x2="12" y2="20"></line>
                    <line x1="6.5" y1="8.5" x2="9.5" y2="8.5"></line>
                    <line x1="6.5" y1="12" x2="9.5" y2="12"></line>
                    <polyline points="15 10 17.5 12 15 14"></polyline>
                  </svg>
                </div>
                <div class="ph-reader-empty-eyebrow">Split-Screen Viewer Primed</div>
                <h2 class="ph-reader-empty-title">Click any paper, page citation, graph node, or code exhibit</h2>
                <div class="ph-reader-empty-body">
                  <p>Click an underlined paper title, a <code>Read PDF</code> badge, a node in the <code>Lineage &amp; Citation Graph</code>, or a page citation (such as <code>p. 4</code>) to open the primary PDF right here at that exact page.</p>
                  <p>Selecting a <code>Code Exhibit</code> pill opens syntax-highlighted source and forensic notes side by side with your reading position anchored on the left.</p>
                </div>
                <div class="ph-reader-empty-samples">
                  <span class="ph-reader-empty-samples-lbl">Or jump straight into a landmark paper or code autopsy:</span>
                  <div class="ph-reader-empty-pill-row">
                    ${(catalog.quick_exhibits || []).map(renderSourcePill).join("")}
                  </div>
                </div>
                <div class="ph-reader-empty-hint">
                  Drag the center divider to resize the split &middot; Click <strong>Hide viewer</strong> above for a single-column layout &middot; Hold <code>Ctrl</code> / <code>&#8984;</code> while clicking any link to open in a new tab.
                </div>
              </div>
            </div>
            <iframe id="phr-source-frame" class="ph-source-frame" title="Inline research document viewer" referrerpolicy="same-origin" src="about:blank" hidden></iframe>
          </div>
        </section>
      </div>
    `;

    const subnavStack = host.querySelector("#phr-subnav-stack");
    const tertiaryBar = host.querySelector("#phr-tertiary-bar");
    const workspace = host.querySelector("#phr-workspace");
    const heroEl = host.querySelector("#phr-hero");
    const viewBody = host.querySelector("#phr-view-body");
    const reader = host.querySelector("#ph-source-reader");
    const emptyState = host.querySelector("#phr-empty-state");
    const frame = host.querySelector("#phr-source-frame");
    const resizer = host.querySelector("#phr-resizer");
    const reopenBtn = host.querySelector("#phr-reopen");
    const closeBtn = host.querySelector("#phr-close-reader");
    const openSepLink = host.querySelector("#phr-open-sep");
    const downloadLink = host.querySelector("#phr-download-pdf");
    const copyLinkBtn = host.querySelector("#phr-copy-link");
    const readerEyebrow = host.querySelector("#phr-reader-eyebrow");
    const readerLabel = host.querySelector("#phr-reader-label");
    const statusRow = host.querySelector("#phr-status-row");
    const statusMsg = host.querySelector("#phr-status-msg");
    const copyFallback = host.querySelector("#phr-copy-fallback");
    let activeSourceEl = null;
    const boundFrameDocs = new WeakSet();

    // Measure sticky top navbar + sub-navbar heights dynamically
    function syncStickyOffsets() {
      const quartoHeader = document.getElementById("quarto-header");
      const topH = quartoHeader ? Math.round(quartoHeader.getBoundingClientRect().height) : 56;
      const isDesktopPinned = window.matchMedia("(min-width: 992px)").matches;
      const subH =
        isDesktopPinned && subnavStack
          ? Math.round(subnavStack.getBoundingClientRect().height)
          : 0;
      host.style.setProperty("--ph-top-nav-h", `${topH}px`);
      host.style.setProperty("--ph-subnav-h", `${subH}px`);
      host.style.setProperty("--ph-sticky-offset", `${topH + subH + 12}px`);
    }

    syncStickyOffsets();
    window.addEventListener("resize", syncStickyOffsets, { passive: true });
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => syncStickyOffsets());
      const qh = document.getElementById("quarto-header");
      if (qh) ro.observe(qh);
      if (subnavStack) ro.observe(subnavStack);
    }

    // Left Rail Scroll-Spy & Chronology Laser Progress Update
    let rafScrollScheduled = false;
    function updateScrollSpyAndTimeline() {
      rafScrollScheduled = false;
      const rail = viewBody.querySelector("#phr-left-rail");
      const mainCol = viewBody.querySelector("#phr-main-col");
      if (!rail || !mainCol) return;

      const stickyTopPx =
        parseFloat(getComputedStyle(host).getPropertyValue("--ph-sticky-offset")) || 120;
      const probeY = stickyTopPx + 54;

      const spyTargets = Array.from(mainCol.querySelectorAll("[data-phr-spy-id]"));
      if (!spyTargets.length) return;

      let activeTarget = spyTargets[0];
      for (const el of spyTargets) {
        const rect = el.getBoundingClientRect();
        if (rect.top <= probeY) {
          activeTarget = el;
        } else {
          break;
        }
      }

      const activeId = activeTarget.getAttribute("data-phr-spy-id");
      let activeLinkEl = null;
      rail.querySelectorAll("[data-phr-rail-target]").forEach((lnk) => {
        const match = lnk.getAttribute("data-phr-rail-target") === activeId;
        lnk.classList.toggle("is-active", match);
        if (match) activeLinkEl = lnk;
      });

      // Keep active rail node gently visible inside the rail container
      if (activeLinkEl && rail.scrollHeight > rail.clientHeight + 20) {
        const rRect = rail.getBoundingClientRect();
        const lRect = activeLinkEl.getBoundingClientRect();
        if (lRect.top < rRect.top + 56 || lRect.bottom > rRect.bottom - 24) {
          const targetScroll =
            rail.scrollTop + (lRect.top - rRect.top) - rail.clientHeight * 0.42;
          rail.scrollTo({ top: Math.max(0, targetScroll), behavior: "auto" });
        }
      }

      // Update Chronology Timeline HUD year & glowing spine ratio
      const hudYear = rail.querySelector("#phr-hud-year");
      const hudFill = rail.querySelector("#phr-hud-fill");
      const spineWrap = rail.querySelector("#phr-tl-spine");
      if (hudYear || hudFill || spineWrap) {
        const yr = activeTarget.getAttribute("data-phr-year");
        if (yr && hudYear) {
          hudYear.textContent = yr;
        }
        const mRect = mainCol.getBoundingClientRect();
        const totalScrollable = Math.max(1, mRect.height - window.innerHeight * 0.55);
        const progressed = Math.max(0, Math.min(1, (probeY - mRect.top) / totalScrollable));
        if (hudFill) {
          hudFill.style.setProperty("--ph-tl-pct", `${(progressed * 100).toFixed(1)}%`);
        }
        if (spineWrap) {
          spineWrap.style.setProperty("--ph-tl-ratio", progressed.toFixed(4));
        }
      }
    }

    window.addEventListener(
      "scroll",
      () => {
        if (!rafScrollScheduled) {
          rafScrollScheduled = true;
          window.requestAnimationFrame(updateScrollSpyAndTimeline);
        }
      },
      { passive: true }
    );

    function setReaderWidth(pct, persist = true) {
      const clamped = Math.round(Math.max(26, Math.min(70, pct)) * 100) / 100;
      state.readerWidthPct = clamped;
      workspace.style.setProperty("--ph-reader-size", `${clamped}%`);
      resizer.setAttribute("aria-valuenow", String(Math.round(clamped)));
      if (persist) syncUrlState();
    }

    function findViewportAnchor(preferredEl = null) {
      if (preferredEl && preferredEl.isConnected) {
        const card = preferredEl.closest ? preferredEl.closest(".ph-entry-card") : null;
        return card || preferredEl;
      }
      for (const card of host.querySelectorAll(".ph-entry-card")) {
        const rect = card.getBoundingClientRect();
        if (rect.bottom > 96 && rect.top < window.innerHeight) {
          return card;
        }
      }
      return null;
    }

    function preserveViewportAnchor(preferredEl, mutateLayoutFn) {
      const isDesktopSplit = !window.matchMedia("(max-width: 1050px)").matches;
      const anchor = isDesktopSplit ? findViewportAnchor(preferredEl) : null;
      const beforeTop = anchor ? anchor.getBoundingClientRect().top : null;
      mutateLayoutFn();
      if (anchor && beforeTop !== null && anchor.isConnected) {
        const afterTop = anchor.getBoundingClientRect().top;
        const delta = afterTop - beforeTop;
        if (Math.abs(delta) > 1) {
          window.scrollBy({ top: delta, behavior: "instant" });
        }
      }
    }

    function showReaderPane(anchorEl = null) {
      const wasOpen = state.readerOpen;
      const apply = () => {
        state.readerOpen = true;
        reader.hidden = false;
        workspace.classList.remove("is-reader-closed");
        document.body.classList.remove("ph-reader-closed");
        reopenBtn.hidden = true;
        if (!wasOpen && state.view === "chronology" && state.chronMode === "graph") {
          state.graphZoom = 1;
          state.graphPanX = 0;
          state.graphPanY = 0;
          viewBody.innerHTML = renderActiveViewHtml();
          bindViewListeners();
        }
      };
      if (!wasOpen) {
        preserveViewportAnchor(anchorEl || activeSourceEl, apply);
      } else {
        apply();
      }
      syncUrlState();
    }

    function closeReaderPane(restoreFocus = true) {
      const wasOpen = state.readerOpen;
      const apply = () => {
        state.readerOpen = false;
        reader.hidden = true;
        workspace.classList.add("is-reader-closed");
        document.body.classList.add("ph-reader-closed");
        reopenBtn.hidden = false;
        if (wasOpen && state.view === "chronology" && state.chronMode === "graph") {
          state.graphZoom = 1;
          state.graphPanX = 0;
          state.graphPanY = 0;
          viewBody.innerHTML = renderActiveViewHtml();
          bindViewListeners();
        }
      };
      if (wasOpen) {
        preserveViewportAnchor(activeSourceEl, apply);
      } else {
        apply();
      }
      syncUrlState();
      if (restoreFocus) {
        const target =
          activeSourceEl && activeSourceEl.isConnected ? activeSourceEl : reopenBtn;
        if (target && !target.hidden) {
          target.focus({ preventScroll: true });
        }
      }
    }

    function markActiveLinks(rawHref) {
      host.querySelectorAll("a[data-source].is-active").forEach((el) => {
        el.classList.remove("is-active");
        el.removeAttribute("aria-current");
      });
      if (!rawHref) return;
      host.querySelectorAll("a[data-source]").forEach((el) => {
        if (el.href === rawHref) {
          el.classList.add("is-active");
          el.setAttribute("aria-current", "true");
        }
      });
    }

    function bindPdfPageChanges(doc) {
      const app = doc.defaultView?.PDFViewerApplication;
      if (!app) return;
      app.initializedPromise.then(
        () => {
          app.eventBus.on("pagechanging", ({ pageNumber }) => {
            const source = state.readerSource;
            if (
              !source?.paper ||
              doc !== frame.contentDocument ||
              !app.isInitialViewSet ||
              pageNumber === source.page ||
              !Number.isInteger(pageNumber)
            ) {
              return;
            }
            source.page = paperPage(source.paper, pageNumber);
            const href = paperHref(source.paper, source.page);
            state.currentSourceHref = new URL(href, window.location.href).href;
            state.currentOpenHref = normalizePaneTarget(href).viewerHref;
            state.currentViewerSrc = state.currentOpenHref;
            openSepLink.href = state.currentOpenHref;
            markActiveLinks(state.currentSourceHref);
            syncUrlState();
          });
        },
        () => {
          /* Keep the requested citation if the viewer fails to load. */
        }
      );
    }

    function bindEmbeddedHtmlSources() {
      let doc;
      try {
        doc = frame.contentDocument;
      } catch (_err) {
        return;
      }
      if (!doc || doc.contentType !== "text/html" || boundFrameDocs.has(doc)) {
        return;
      }
      try {
        if (new URL(doc.URL).pathname.endsWith("/pdf-viewer/web/viewer.html")) {
          boundFrameDocs.add(doc);
          bindPdfPageChanges(doc);
          return;
        }
      } catch (_err) {
        return;
      }
      boundFrameDocs.add(doc);
      doc.documentElement.setAttribute("data-theme", currentTheme());
      doc.addEventListener(
        "click",
        (ev) => {
          if (
            ev.defaultPrevented ||
            ev.button !== 0 ||
            ev.ctrlKey ||
            ev.metaKey ||
            ev.shiftKey ||
            ev.altKey
          ) {
            return;
          }
          const link = ev.target.closest ? ev.target.closest("a[href]") : null;
          if (!link || link.hasAttribute("download")) return;
          const url = new URL(link.getAttribute("href") || "", doc.baseURI);
          if (url.origin !== window.location.origin) return;
          if (/\.pdf$/i.test(url.pathname)) {
            ev.preventDefault();
            ev.stopPropagation();
            openSourceInReader(url.href, link.textContent.trim() || "Referenced PDF", activeSourceEl);
          }
        },
        true
      );
    }

    frame.addEventListener("load", () => {
      bindEmbeddedHtmlSources();
    });

    function openSourceInReader(rawHref, label, triggerEl = null, shareMeta = null) {
      const norm = normalizePaneTarget(rawHref);
      if (!norm) return false;

      activeSourceEl = triggerEl || activeSourceEl;
      state.hasLoadedAnySource = true;
      state.currentLabel = label;
      state.currentKind = norm.kind;
      state.currentOpenHref = norm.viewerHref;
      state.currentRawPdfHref = norm.rawPdfHref;

      state.currentSourceHref = new URL(rawHref, window.location.href).href;
      state.currentShareHref = norm.viewerHref;
      state.readerSource = null;
      const target = new URL(norm.rawPdfHref || norm.viewerHref, norm.viewerHref);
      const paper =
        (shareMeta && shareMeta.paperId) ||
        target.pathname.match(/\/papers\/([\w-]+)\.pdf$/i)?.[1];
      const exhibit =
        (shareMeta && shareMeta.exhibitId) ||
        target.pathname.match(/\/exhibits\/([\w-]+)\.html$/i)?.[1];
      if (paper && Object.hasOwn(papersById, paper)) {
        const rawPg =
          (shareMeta && shareMeta.page) ||
          new URLSearchParams(norm.hash.slice(1)).get("page");
        state.readerSource = { paper, page: paperPage(paper, rawPg) };
      } else if (exhibit) {
        state.readerSource = { exhibit };
      }

      showReaderPane(activeSourceEl);
      markActiveLinks(state.currentSourceHref);

      if (emptyState) emptyState.hidden = true;
      frame.hidden = false;
      openSepLink.hidden = false;
      copyLinkBtn.hidden = false;
      closeBtn.textContent = "Close";

      readerEyebrow.textContent =
        norm.kind === "pdf" ? "Mozilla PDF.js Inline Reader" : "Forensic Code Exhibit";
      readerLabel.textContent = label;
      frame.title = label;
      openSepLink.href = norm.viewerHref;

      if (norm.kind === "pdf" && norm.rawPdfHref) {
        downloadLink.href = norm.rawPdfHref;
        downloadLink.hidden = false;
      } else {
        downloadLink.hidden = true;
        downloadLink.removeAttribute("href");
      }

      statusRow.hidden = true;
      statusMsg.textContent = "";
      copyFallback.hidden = true;

      if (
        norm.kind === "pdf" &&
        state.currentDocKey === norm.docKey &&
        state.currentViewerSrc !== "about:blank"
      ) {
        try {
          const win = frame.contentWindow;
          if (win && win.document?.body) {
            const nextHash = norm.hash || "";
            if (win.location.hash !== nextHash) {
              win.location.hash = nextHash;
            } else if (win.PDFViewerApplication && win.PDFViewerApplication.pdfLinkService) {
              win.PDFViewerApplication.pdfLinkService.setHash(nextHash.replace(/^#/, ""));
            }
            state.currentViewerSrc = norm.viewerHref;
            if (window.matchMedia("(max-width: 1050px)").matches) {
              reader.scrollIntoView({ block: "start", behavior: "smooth" });
            }
            return true;
          }
        } catch (_err) {
          /* fall through to full src assignment */
        }
      }

      state.currentDocKey = norm.docKey;
      state.currentViewerSrc = norm.viewerHref;
      frame.src = norm.viewerHref;

      if (window.matchMedia("(max-width: 1050px)").matches) {
        reader.scrollIntoView({ block: "start", behavior: "smooth" });
      }
      return true;
    }

    function updateViewDom(preserveSearchFocus = false) {
      let caretPos = null;
      let focusId = null;
      if (preserveSearchFocus) {
        const activeInp = document.activeElement;
        if (activeInp && (activeInp.id === "phr-search" || activeInp.id === "phr-lg-search")) {
          focusId = activeInp.id;
          caretPos = activeInp.selectionStart;
        }
      }

      heroEl.innerHTML = renderHeroInnerHtml();
      tertiaryBar.hidden = state.view !== "chronology";
      host.querySelectorAll("[data-phr-chron-mode]").forEach((btn) => {
        btn.setAttribute(
          "aria-pressed",
          String(btn.getAttribute("data-phr-chron-mode") === state.chronMode)
        );
      });
      host.querySelectorAll("[data-phr-view]").forEach((tab) => {
        tab.setAttribute(
          "aria-selected",
          String(tab.getAttribute("data-phr-view") === state.view)
        );
      });

      viewBody.innerHTML = renderActiveViewHtml();
      syncStickyOffsets();
      bindViewListeners();
      updateScrollSpyAndTimeline();

      if (state.currentSourceHref) {
        markActiveLinks(state.currentSourceHref);
      }
      if (preserveSearchFocus && focusId) {
        const nextInp = viewBody.querySelector(`#${focusId}`);
        if (nextInp) {
          nextInp.focus();
          if (caretPos !== null) {
            nextInp.setSelectionRange(caretPos, caretPos);
          }
        }
      }
      syncUrlState();
    }

    function jumpToMilestone(entryId, targetView = "chronology") {
      if (isLegacyNovelTarget(entryId)) {
        entryId = "equal-sum-xsmrx";
        targetView = "novel";
      }
      let needsRender = false;
      if (state.view !== targetView) {
        state.view = targetView;
        needsRender = true;
      }
      if (targetView === "chronology") {
        if (state.chronMode !== "timeline") {
          state.chronMode = "timeline";
          needsRender = true;
        }
        const targetItem = entriesById[entryId];
        if (targetItem && !matchesFilters(targetItem)) {
          state.era = "all";
          state.topic = "all";
          state.contract = "all";
          state.query = "";
          needsRender = true;
        }
      }
      if (targetView === "novel" && state.novelCatFilter !== "all") {
        state.novelCatFilter = "all";
        needsRender = true;
      }
      if (targetView === "foundations" && state.pillar !== "all" && state.pillar !== entryId) {
        state.pillar = "all";
        needsRender = true;
      }
      if (needsRender) {
        updateViewDom(false);
      }
      const domId =
        targetView === "chronology"
          ? `entry-${entryId}`
          : targetView === "foundations"
            ? `foundation-${entryId}`
            : targetView === "boundaries"
              ? `boundary-${entryId}`
              : `novel-${entryId}`;
      const el = document.getElementById(domId) || document.getElementById(entryId);
      if (el) {
        const next = new URL(window.location.href);
        next.hash = el.id;
        window.history.replaceState(window.history.state, "", next);
        if (state.readerSource) state.currentShareHref = next.href;
        host.querySelectorAll(".ph-entry-card.is-highlighted").forEach((c) =>
          c.classList.remove("is-highlighted")
        );
        el.classList.add("is-highlighted");
        el.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }

    // Bind Lineage Graph interactive hover spotlight, pan/zoom & click-to-open-PDF
    function bindLineageGraphListeners() {
      const graphWrap = viewBody.querySelector("#phr-lineage-graph");
      if (!graphWrap) return;

      const svg = graphWrap.querySelector("#phr-lg-svg");
      const viewport = graphWrap.querySelector("#phr-lg-viewport");
      const canvas = graphWrap.querySelector("#phr-lg-canvas");
      const inspector = graphWrap.querySelector("#phr-lg-inspector");
      const searchInp = graphWrap.querySelector("#phr-lg-search");
      const topicSel = graphWrap.querySelector("#phr-lg-topic");
      const sizingSel = graphWrap.querySelector("#phr-lg-sizing");

      function applyTransform() {
        if (!viewport) return;
        viewport.setAttribute(
          "transform",
          `translate(${state.graphPanX.toFixed(1)}, ${state.graphPanY.toFixed(
            1
          )}) scale(${state.graphZoom.toFixed(3)})`
        );
      }

      function computeTransitiveLineage(focusId) {
        const ancestors = new Set();
        const descendants = new Set();
        const qUp = [focusId];
        while (qUp.length) {
          const cur = qUp.shift();
          const item = entriesById[cur];
          if (!item) continue;
          for (const p of item.builds_upon || []) {
            if (!ancestors.has(p)) {
              ancestors.add(p);
              qUp.push(p);
            }
          }
        }
        const qDown = [focusId];
        while (qDown.length) {
          const cur = qDown.shift();
          const item = entriesById[cur];
          if (!item) continue;
          for (const ch of item.built_upon_by || []) {
            if (!descendants.has(ch)) {
              descendants.add(ch);
              qDown.push(ch);
            }
          }
        }
        return { ancestors, descendants };
      }

      function applySpotlight(focusId) {
        const effectiveId = focusId || state.graphSelectedId;
        if (!effectiveId || !entriesById[effectiveId]) {
          svg.classList.remove("has-spotlight");
          svg.querySelectorAll(".is-focus, .is-ancestor, .is-descendant").forEach((el) => {
            el.classList.remove("is-focus", "is-ancestor", "is-descendant");
          });
          svg
            .querySelectorAll(".is-ancestor-edge, .is-descendant-edge, .is-ph-active-edge")
            .forEach((el) => {
              el.classList.remove("is-ancestor-edge", "is-descendant-edge", "is-ph-active-edge");
            });
          if (inspector) {
            inspector.innerHTML = renderGraphInspectorInner(null);
          }
          return;
        }

        const { ancestors, descendants } = computeTransitiveLineage(effectiveId);
        const upSet = new Set([effectiveId, ...ancestors]);
        const downSet = new Set([effectiveId, ...descendants]);
        const activePhTerms = new Set();

        svg.classList.add("has-spotlight");

        svg.querySelectorAll(".ph-lg-edge").forEach((edge) => {
          const from = edge.getAttribute("data-edge-from");
          const to = edge.getAttribute("data-edge-to");
          const phTo = edge.getAttribute("data-edge-ph");
          const isAnc = to && upSet.has(from) && upSet.has(to) && from !== effectiveId;
          const isDesc = to && downSet.has(from) && downSet.has(to) && to !== effectiveId;
          const isPh = phTo && downSet.has(from);
          edge.classList.toggle("is-ancestor-edge", Boolean(isAnc));
          edge.classList.toggle("is-descendant-edge", Boolean(isDesc));
          edge.classList.toggle("is-ph-active-edge", Boolean(isPh));
          if (isPh) activePhTerms.add(phTo);
        });

        svg.querySelectorAll("[data-lg-node]").forEach((nd) => {
          const nid = nd.getAttribute("data-lg-node");
          nd.classList.toggle("is-focus", nid === effectiveId);
          nd.classList.toggle("is-ancestor", ancestors.has(nid));
          nd.classList.toggle("is-descendant", descendants.has(nid));
        });

        svg.querySelectorAll("[data-lg-ph]").forEach((phNd) => {
          const pid = phNd.getAttribute("data-lg-ph");
          phNd.classList.toggle("is-descendant", activePhTerms.has(pid));
        });

        if (inspector) {
          inspector.innerHTML = renderGraphInspectorInner(entriesById[effectiveId]);
        }
      }

      if (state.graphSelectedId) {
        applySpotlight(state.graphSelectedId);
      }

      svg.querySelectorAll("[data-lg-node]").forEach((nd) => {
        const nid = nd.getAttribute("data-lg-node");
        nd.addEventListener("mouseenter", () => applySpotlight(nid));
        nd.addEventListener("focus", () => applySpotlight(nid));
        nd.addEventListener("mouseleave", () => applySpotlight(null));
        nd.addEventListener("blur", () => applySpotlight(null));
        nd.addEventListener("click", (ev) => {
          ev.stopPropagation();
          state.graphSelectedId = nid;
          svg.querySelectorAll("[data-lg-node].is-selected").forEach((el) =>
            el.classList.remove("is-selected")
          );
          nd.classList.add("is-selected");
          applySpotlight(nid);
          const item = entriesById[nid];
          const target = item ? primaryTargetForEntry(item) : null;
          if (target) {
            openSourceInReader(target.href, target.label, nd, target);
          }
        });
        nd.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            nd.dispatchEvent(new MouseEvent("click", { bubbles: true }));
          }
        });
      });

      if (searchInp) {
        searchInp.addEventListener("input", () => {
          state.graphQuery = searchInp.value;
          updateViewDom(true);
        });
      }
      if (topicSel) {
        topicSel.addEventListener("change", () => {
          state.graphTopic = topicSel.value;
          updateViewDom(false);
        });
      }
      if (sizingSel) {
        sizingSel.addEventListener("change", () => {
          state.graphSizing = sizingSel.value;
          updateViewDom(false);
        });
      }

      graphWrap.querySelectorAll("[data-lg-zoom]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const mode = btn.getAttribute("data-lg-zoom");
          if (mode === "reset") {
            state.graphZoom = 1;
            state.graphPanX = 0;
            state.graphPanY = 0;
          } else if (mode === "in") {
            state.graphZoom = Math.min(GRAPH_ZOOM_MAX, state.graphZoom * 1.22);
          } else if (mode === "out") {
            state.graphZoom = Math.max(GRAPH_ZOOM_MIN, state.graphZoom / 1.22);
          }
          applyTransform();
        });
      });

      // Drag-to-pan & Ctrl/Meta+wheel-to-zoom on SVG stage
      if (canvas) {
        let dragStart = null;
        canvas.addEventListener("pointerdown", (ev) => {
          if (ev.button !== 0) return;
          if (ev.target.closest && ev.target.closest(".ph-lg-node")) return;
          dragStart = {
            x: ev.clientX,
            y: ev.clientY,
            panX: state.graphPanX,
            panY: state.graphPanY,
            moved: false,
          };
          canvas.classList.add("is-panning");
          canvas.setPointerCapture(ev.pointerId);
        });
        canvas.addEventListener("pointermove", (ev) => {
          if (!dragStart) return;
          const rect = canvas.getBoundingClientRect();
          const { W: curW, H: curH } = activeGraphDims();
          const scaleX = curW / Math.max(1, rect.width);
          const scaleY = curH / Math.max(1, rect.height);
          const dx = ev.clientX - dragStart.x;
          const dy = ev.clientY - dragStart.y;
          if (Math.abs(dx) > 3 || Math.abs(dy) > 3) dragStart.moved = true;
          state.graphPanX = dragStart.panX + dx * scaleX;
          state.graphPanY = dragStart.panY + dy * scaleY;
          applyTransform();
        });
        const endDrag = (ev) => {
          if (!dragStart) return;
          const wasClick = !dragStart.moved;
          dragStart = null;
          canvas.classList.remove("is-panning");
          if (wasClick && !(ev.target.closest && ev.target.closest(".ph-lg-node"))) {
            state.graphSelectedId = null;
            svg.querySelectorAll("[data-lg-node].is-selected").forEach((el) =>
              el.classList.remove("is-selected")
            );
            applySpotlight(null);
          }
        };
        canvas.addEventListener("pointerup", endDrag);
        canvas.addEventListener("pointercancel", endDrag);

        canvas.addEventListener(
          "wheel",
          (ev) => {
            if (!ev.ctrlKey && !ev.metaKey) return;
            ev.preventDefault();
            const factor = ev.deltaY < 0 ? 1.11 : 1 / 1.11;
            state.graphZoom = Math.max(
              GRAPH_ZOOM_MIN,
              Math.min(GRAPH_ZOOM_MAX, state.graphZoom * factor)
            );
            applyTransform();
          },
          { passive: false }
        );
      }
    }

    function bindViewListeners() {
      const searchInp = viewBody.querySelector("#phr-search");
      if (searchInp) {
        searchInp.addEventListener("input", () => {
          state.query = searchInp.value;
          updateViewDom(true);
        });
      }

      viewBody.querySelectorAll("[data-phr-era]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.era = btn.getAttribute("data-phr-era") || "all";
          updateViewDom(false);
        });
      });

      viewBody.querySelectorAll("[data-phr-topic]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.topic = btn.getAttribute("data-phr-topic") || "all";
          updateViewDom(false);
        });
      });

      viewBody.querySelectorAll("[data-phr-contract]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.contract = btn.getAttribute("data-phr-contract") || "all";
          updateViewDom(false);
        });
      });

      viewBody.querySelectorAll("[data-phr-pillar]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.pillar = btn.getAttribute("data-phr-pillar") || "all";
          updateViewDom(false);
        });
      });

      viewBody.querySelectorAll("[data-phr-reset-filters]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.era = "all";
          state.topic = "all";
          state.contract = "all";
          state.query = "";
          updateViewDom(false);
        });
      });

      // SOTA Multi-Dimensional Benchmark Explorer controls
      viewBody.querySelectorAll("[data-phr-sota-cat]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const nextCatId = btn.getAttribute("data-phr-sota-cat");
          if (!nextCatId || nextCatId === state.sotaCatId) return;
          state.sotaCatId = nextCatId;
          state.sotaMachine = "all";
          state.sotaCase = "all";
          const nextCat = sotaCats.find((c) => c.id === nextCatId);
          if (nextCat && nextCat.columns) {
            const pref =
              nextCat.columns.find((c) => c.key === "batch_ns") ||
              nextCat.columns.find((c) => c.key === "build_mkeys_s") ||
              nextCat.columns[0];
            if (pref) {
              state.sotaSortKey = pref.key;
              state.sotaSortDir = pref.better === "higher" ? "desc" : "asc";
            }
          }
          updateViewDom(false);
        });
      });

      for (const [selector, field] of [
        ["[data-phr-sota-hw]", "sotaMachine"],
        ["[data-phr-sota-case]", "sotaCase"],
      ]) {
        viewBody.querySelector(selector)?.addEventListener("change", (event) => {
          state[field] = event.target.value;
          updateViewDom(false);
          viewBody.querySelector(selector)?.focus({ preventScroll: true });
        });
      }

      viewBody.querySelectorAll("[data-phr-sota-layout]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.sotaGroupMode = btn.getAttribute("data-phr-sota-layout") || "grouped";
          updateViewDom(false);
        });
      });

      viewBody.querySelectorAll("[data-phr-sota-sort]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const key = btn.getAttribute("data-phr-sota-sort");
          const better = btn.getAttribute("data-phr-better") || "lower";
          if (!key) return;
          if (state.sotaSortKey === key) {
            state.sotaSortDir = state.sotaSortDir === "asc" ? "desc" : "asc";
          } else {
            state.sotaSortKey = key;
            state.sotaSortDir = better === "higher" ? "desc" : "asc";
          }
          updateViewDom(false);
        });
      });

      // Novel Contributions category filter
      viewBody.querySelectorAll("[data-phr-novel-cat]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.novelCatFilter = btn.getAttribute("data-phr-novel-cat") || "all";
          updateViewDom(false);
        });
      });

      bindLineageGraphListeners();
    }

    // 2nd-level sub-navbar tab switching
    host.querySelectorAll("[data-phr-view]").forEach((tab) => {
      tab.addEventListener("click", () => {
        const nextView = tab.getAttribute("data-phr-view");
        if (!nextView || nextView === state.view) return;
        state.view = nextView;
        updateViewDom(false);
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });

    // 3rd-level chronology sub-navbar mode switching
    host.querySelectorAll("[data-phr-chron-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = btn.getAttribute("data-phr-chron-mode");
        if (!nextMode || nextMode === state.chronMode) return;
        state.chronMode = nextMode;
        updateViewDom(false);
      });
    });

    // Delegated clicks: copy code, rail smooth jump, lineage jump, view switch, and inline PDF/Exhibit reader
    host.addEventListener("click", async (ev) => {
      const copyBtn = ev.target.closest ? ev.target.closest("[data-phr-copy-code]") : null;
      if (copyBtn) {
        const rawCode = decodeURIComponent(copyBtn.getAttribute("data-phr-copy-code") || "");
        try {
          await navigator.clipboard.writeText(rawCode);
          copyBtn.textContent = "Copied!";
          setTimeout(() => {
            if (copyBtn.isConnected) copyBtn.textContent = "Copy";
          }, 1400);
        } catch (_err) {
          copyBtn.textContent = "Select & Copy";
        }
        return;
      }

      const lgJumpBtn = ev.target.closest ? ev.target.closest("[data-lg-jump-card]") : null;
      if (lgJumpBtn) {
        ev.preventDefault();
        const id = lgJumpBtn.getAttribute("data-lg-jump-card");
        jumpToMilestone(id, "chronology");
        const works = document.getElementById(`entry-${id}`)?.querySelector(".ph-cite-works");
        if (works) works.open = true;
        return;
      }

      const railLink = ev.target.closest ? ev.target.closest("[data-phr-rail-target]") : null;
      if (
        railLink &&
        ev.button === 0 &&
        !ev.ctrlKey &&
        !ev.metaKey &&
        !ev.shiftKey &&
        !ev.altKey
      ) {
        const tid = railLink.getAttribute("data-phr-rail-target");
        const targetEl = tid ? document.getElementById(tid) : null;
        if (targetEl) {
          ev.preventDefault();
          targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
          return;
        }
      }

      const jumpLink = ev.target.closest ? ev.target.closest("[data-phr-jump]") : null;
      if (
        jumpLink &&
        ev.button === 0 &&
        !ev.ctrlKey &&
        !ev.metaKey &&
        !ev.shiftKey &&
        !ev.altKey
      ) {
        ev.preventDefault();
        jumpToMilestone(jumpLink.getAttribute("data-phr-jump"), "chronology");
        return;
      }

      const switchViewLink = ev.target.closest
        ? ev.target.closest("[data-phr-switch-view]")
        : null;
      if (
        switchViewLink &&
        ev.button === 0 &&
        !ev.ctrlKey &&
        !ev.metaKey &&
        !ev.shiftKey &&
        !ev.altKey
      ) {
        ev.preventDefault();
        const v = switchViewLink.getAttribute("data-phr-switch-view");
        const t = switchViewLink.getAttribute("data-phr-target");
        if (t) {
          jumpToMilestone(t, v);
        } else if (v) {
          state.view = v;
          updateViewDom(false);
        }
        return;
      }

      // Intercept plain primary clicks on same-origin data-source links
      if (
        ev.defaultPrevented ||
        ev.button !== 0 ||
        ev.ctrlKey ||
        ev.metaKey ||
        ev.shiftKey ||
        ev.altKey
      ) {
        return;
      }
      const srcLink = ev.target.closest ? ev.target.closest("a[data-source]") : null;
      if (!srcLink || srcLink.hasAttribute("download")) return;
      const dest = new URL(srcLink.href, window.location.href);
      if (dest.origin !== window.location.origin) return;
      ev.preventDefault();
      const label =
        srcLink.getAttribute("data-source-label") || srcLink.textContent.trim();
      openSourceInReader(dest.href, label, srcLink);
    });

    closeBtn.addEventListener("click", () => closeReaderPane(true));
    reopenBtn.addEventListener("click", () => showReaderPane());

    copyLinkBtn.addEventListener("click", async () => {
      const linkToCopy = state.readerSource ? window.location.href : state.currentOpenHref;
      if (!linkToCopy) return;
      statusRow.hidden = false;
      try {
        await navigator.clipboard.writeText(linkToCopy);
        statusMsg.textContent = "Copied shareable reader link to clipboard.";
        copyFallback.hidden = true;
      } catch (_err) {
        statusMsg.textContent = "Copy the selected reader URL:";
        copyFallback.value = linkToCopy;
        copyFallback.hidden = false;
        copyFallback.focus();
        copyFallback.select();
      }
    });

    // Draggable & keyboard-accessible split resizer
    resizer.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      ev.preventDefault();
      resizer.setPointerCapture(ev.pointerId);
      document.body.classList.add("ph-resizing-reader");
      const onMove = (ptr) => {
        const bounds = workspace.getBoundingClientRect();
        if (bounds.width <= 0) return;
        const pct = ((bounds.right - ptr.clientX) / bounds.width) * 100;
        setReaderWidth(pct, false);
      };
      const onEnd = () => {
        syncUrlState();
        document.body.classList.remove("ph-resizing-reader");
        resizer.removeEventListener("pointermove", onMove);
        resizer.removeEventListener("pointerup", onEnd);
        resizer.removeEventListener("pointercancel", onEnd);
      };
      resizer.addEventListener("pointermove", onMove);
      resizer.addEventListener("pointerup", onEnd);
      resizer.addEventListener("pointercancel", onEnd);
    });

    resizer.addEventListener("keydown", (ev) => {
      if (!["ArrowLeft", "ArrowRight", "Home"].includes(ev.key)) return;
      ev.preventDefault();
      if (ev.key === "Home") {
        setReaderWidth(45);
      } else {
        const delta = ev.key === "ArrowLeft" ? 2 : -2;
        setReaderWidth(state.readerWidthPct + delta);
      }
    });

    // Propagate live Quarto dark/light theme toggles to heat-map colors & Code Exhibits
    let lastObservedTheme = currentTheme();
    const themeObs = new MutationObserver(() => {
      const nextTheme = currentTheme();
      if (nextTheme === lastObservedTheme) return;
      lastObservedTheme = nextTheme;
      if (state.view === "foundations") {
        updateViewDom(false);
      }
      if (state.currentKind === "html" && frame.contentWindow) {
        try {
          frame.contentWindow.postMessage(
            { phTheme: nextTheme },
            window.location.origin
          );
        } catch (_err) {
          /* ignore */
        }
      }
    });
    themeObs.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-bs-theme"],
    });
    themeObs.observe(document.body, {
      attributes: true,
      attributeFilter: ["class"],
    });

    bindViewListeners();
    updateScrollSpyAndTimeline();

    // Honor doc=<id> for both papers and exhibits, plus legacy exhibit=<id> and readerWidth.
    const initWidth = Number(params.get("readerWidth"));
    if (initWidth && Number.isFinite(initWidth)) {
      setReaderWidth(initWidth, false);
    }
    const initDoc = params.get("doc");
    if (initDoc && Object.hasOwn(papersById, initDoc)) {
      const initPage = paperPage(initDoc, params.get("page"));
      openSourceInReader(
        paperHref(initDoc, initPage),
        `${papersById[initDoc].year} · ${initDoc} (p. ${initPage})`
      );
    } else if (initDoc || params.get("exhibit")) {
      const initExhibit = params.get("exhibit") || initDoc;
      const matches = (cite) => cite.exhibit_id === initExhibit;
      const knownExhibit =
        catalog.quick_exhibits?.some(matches) ||
        catalog.chronology?.some(
          (item) => item.primary_exhibit_id === initExhibit || item.citations?.some(matches)
        ) ||
        catalog.foundations?.some((pillar) => pillar.citations?.some(matches)) ||
        catalog.novel?.some((item) => item.closest_prior_citations?.some(matches)) ||
        catalog.boundaries?.some((bnd) => bnd.citations?.some(matches));
      if (knownExhibit) {
        openSourceInReader(exhibitHref(initExhibit), `Code Exhibit · ${initExhibit}`);
      }
    }

    function applyHashTarget() {
      if (!window.location.hash || window.location.hash.length <= 1) return;
      const targetId = window.location.hash.slice(1);
      if (isLegacyNovelTarget(targetId)) {
        jumpToMilestone(targetId, "novel");
        return;
      }
      const hRoute = inferRouteFromHash(window.location.hash);
      let changed = false;
      if (hRoute && hRoute.view && state.view !== hRoute.view) {
        state.view = hRoute.view;
        changed = true;
      }
      if (hRoute && hRoute.chronMode && state.chronMode !== hRoute.chronMode) {
        state.chronMode = hRoute.chronMode;
        changed = true;
      }
      if (changed) {
        updateViewDom(false);
      }
      // Older links shortened the BinaryFuse algorithm name.
      const filterId = "entry-xor_binaryfuse_ribbon";
      const targetEl = document.getElementById(
        targetId === filterId.replace("binary", "") ? filterId : targetId
      );
      if (targetEl) {
        setTimeout(() => targetEl.scrollIntoView({ block: "start" }), 60);
      }
    }

    applyHashTarget();
    window.addEventListener("hashchange", applyHashTarget);

    globalThis.PerfectHashResearch = {
      getState: () => ({ ...state }),
      openSourceInReader,
      closeReaderPane,
      setReaderWidth,
      jumpToMilestone,
    };
  }

  function init() {
    document.querySelectorAll("[data-ph-research]").forEach((host) => {
      mountResearchHub(host);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
