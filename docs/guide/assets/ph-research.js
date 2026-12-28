// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Interactive 3-view Research Hub & Split-Pane Inline PDF.js / Code Exhibit
// Reader for https://perfecthash.trent.me/research/

(function () {
  "use strict";

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  const CODE_KEYWORDS = new Set([
    "if", "else", "for", "while", "do", "switch", "case", "default", "break",
    "continue", "return", "static", "inline", "const", "extern", "typedef",
    "struct", "union", "enum", "sizeof", "goto", "register", "volatile",
    "constexpr", "template", "typename", "namespace", "class", "public",
    "private", "auto", "bool", "true", "false", "nullptr", "__device__",
    "__global__", "__host__", "__forceinline__", "__shared__", "__restrict__",
    "fn", "pub", "let", "mut", "impl", "use", "mod", "match", "unsafe",
    "final", "package", "import", "throws", "new", "this",
  ]);

  const CODE_TYPES = new Set([
    "void", "int", "unsigned", "long", "short", "char", "float", "double",
    "size_t", "uintptr_t", "int32_t", "int64_t", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t", "__uint128_t", "u8", "u16", "u32", "u64", "u128",
    "usize", "isize", "ULONG", "ULONGLONG", "USHORT", "BYTE", "PBYTE",
    "BOOLEAN", "HRESULT", "VOID", "PGRAPH", "cmph_uint32", "cmph_uint8",
    "__m128i", "__m256i", "__m512i", "uint32x4_t", "uint64x2_t", "svuint64_t",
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
          cls = "ph-tok-num";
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

  function mountResearchHub(host) {
    const catalog = globalThis.PERFECTHASH_RESEARCH_DATA;
    if (!catalog) {
      host.innerHTML = `<div class="alert alert-danger">Missing PERFECTHASH_RESEARCH_DATA catalog.</div>`;
      return;
    }

    if (globalThis.PerfectHashTooltips && catalog.tooltips) {
      globalThis.PerfectHashTooltips.register(catalog.tooltips);
    }

    const papersById = catalog.papers || {};
    const entriesById = Object.create(null);
    for (const item of catalog.chronology || []) {
      entriesById[item.id] = item;
    }

    const params = new URLSearchParams(window.location.search);
    const validViews = new Set(["chronology", "foundations", "novel"]);
    const initialView = validViews.has(params.get("view"))
      ? params.get("view")
      : "chronology";

    const readerOpenByDefault = !window.matchMedia("(max-width: 1050px)").matches;
    const startWithPrimedReader = params.get("reader") === "open" ||
      (readerOpenByDefault && params.get("reader") !== "closed");
    const initialFoundations = initialView === "foundations";
    const contract = params.get(initialFoundations ? "timelineContract" : "contract");
    const sotaContract = params.get(initialFoundations ? "contract" : "sota");
    const pillars = catalog.foundations || [];

    const state = {
      view: initialView,
      era: params.get("era") || "all",
      topic: params.get("topic") || "all",
      contract: catalog.contracts?.some((c) => c.id === contract) ? contract : "all",
      sotaContract: catalog.sota_matrix?.some((r) => r.contract_id === sotaContract) ? sotaContract : "all",
      pillar: pillars.find((item) => item.id === params.get("pillar"))?.id || "all",
      query: params.get("q") || "",
      readerOpen: startWithPrimedReader,
      readerWidthPct: 48,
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
      selectedLinkSelector: null,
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
        if (value) next.searchParams.set(name, value);
        else next.searchParams.delete(name);
      }
      set("view", state.view !== "chronology" && state.view);
      set("era", state.era !== "all" && state.era);
      set("topic", state.topic !== "all" && state.topic);
      // The timeline and the foundations leaderboard filter independently.
      const foundations = state.view === "foundations";
      const activeContract = foundations ? state.sotaContract : state.contract;
      set("contract", activeContract !== "all" && activeContract);
      set("timelineContract", foundations && state.contract !== "all" && state.contract);
      set("sota", !foundations && state.sotaContract !== "all" && state.sotaContract);
      set("pillar", state.pillar !== "all" && state.pillar);
      set("q", state.query.trim());

      const source = state.readerOpen && state.readerSource;
      set("doc", source?.paper || source?.exhibit);
      set("page", source?.page);
      next.searchParams.delete("exhibit");
      const readerMode = state.readerOpen ? "open" : "closed";
      set("reader", !source && state.readerOpen !== readerOpenByDefault && readerMode);
      set("readerWidth", state.readerWidthPct !== 48 && state.readerWidthPct);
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

    function renderPerfCompare(perf) {
      if (!perf) return "";
      return `
        <div class="ph-perf-compare">
          <div class="ph-perf-hdr">
            <span>Empirical Profile &amp; Apples-to-Apples Comparison</span>
            <span>Contract: ${escapeHtml(perf.contract_label || "Matched")}</span>
          </div>
          <div class="ph-perf-grid">
            <div class="ph-perf-cell">
              <span class="ph-perf-cell-lbl">Published Flagship Claim</span>
              <div>${perf.claimed_html}</div>
            </div>
            <div class="ph-perf-cell">
              <span class="ph-perf-cell-lbl">Modern Fleet Re-Benchmark</span>
              <div>${perf.rerun_html}</div>
            </div>
            <div class="ph-perf-cell ph-perf-cell-ph">
              <span class="ph-perf-cell-lbl">PerfectHash (Same Contract)</span>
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
        <article class="ph-entry-card" id="entry-${escapeHtml(item.id)}">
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

    function renderChronologyView() {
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
            <section class="ph-era-section" id="era-${escapeHtml(era.id)}">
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
          <div class="ph-filter-row"><span class="ph-filter-lbl">Contract:</span>${contractPills}</div>
        </div>
        ${sectionsHtml}
      `;
    }

    function renderSotaBenchmarkExplorer() {
      const rows = (catalog.sota_matrix || []).filter(
        (r) => state.sotaContract === "all" || r.contract_id === state.sotaContract
      );
      if (!catalog.sota_matrix || !catalog.sota_matrix.length) return "";
      const tabs = [
        { id: "all", label: "All Contracts" },
        { id: "c2_id", label: "Prescribed ID / Static Function" },
        { id: "c1_slot", label: "Minimal Slot [0, N)" },
        { id: "c3_checked", label: "Checked Exact Map" },
        { id: "gpu", label: "GPU Build & Device Probe" },
      ]
        .map(
          (t) =>
            `<button type="button" class="ph-filter-pill" data-phr-sota-tab="${escapeHtml(
              t.id
            )}" aria-pressed="${state.sotaContract === t.id}">${escapeHtml(
              t.label
            )}</button>`
        )
        .join("");

      const bodyRows = rows
        .map(
          (r) => `
          <tr class="${r.is_perfecthash ? "is-ph-row" : ""}">
            <td><strong>${r.system_html}</strong></td>
            <td>${escapeHtml(r.contract)}</td>
            <td>${escapeHtml(r.workload)}</td>
            <td class="num">${escapeHtml(r.bpk)}</td>
            <td>${escapeHtml(r.hardware)}</td>
            <td class="num"><strong>${escapeHtml(r.throughput)}</strong></td>
            <td class="num">${escapeHtml(r.chain_or_build)}</td>
            <td>${r.notes_html}</td>
          </tr>
        `
        )
        .join("");

      return `
        <section class="ph-sota-matrix-wrap" id="sota-cross-hardware-matrix">
          <div class="ph-sota-matrix-hdr">
            <h3 class="ph-sota-matrix-title">Cross-Hardware Apples-to-Apples SOTA Lookup &amp; Construction Leaderboard</h3>
            <div class="ph-filter-row">${tabs}</div>
          </div>
          <div class="ph-sota-table-scroll">
            <table class="ph-sota-table">
              <thead>
                <tr>
                  <th>System / Primitive</th>
                  <th>Contract</th>
                  <th>Workload</th>
                  <th class="num">Space (bpk)</th>
                  <th>Measured Hardware</th>
                  <th class="num">Batch / Query</th>
                  <th class="num">Serial Chain / Build</th>
                  <th>Key Architectural Note</th>
                </tr>
              </thead>
              <tbody>${bodyRows}</tbody>
            </table>
          </div>
        </section>
      `;
    }

    function renderFoundationsView() {
      const pillarPills = [{ id: "all", pillar_tag: "All pillars" }, ...pillars]
        .map((item) => `<button type="button" class="ph-filter-pill"
          data-phr-pillar="${escapeHtml(item.id)}" aria-pressed="${item.id === state.pillar}">${escapeHtml(
            item.pillar_tag
          )}</button>`)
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
            )}">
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
        ${catalog.foundations_intro_html || ""}
        ${renderSotaBenchmarkExplorer()}
        <div class="ph-filter-panel">
          <div class="ph-filter-row" role="group" aria-label="Filter by pillar">${pillarPills}</div>
        </div>
        <div class="ph-entry-list">${cards}</div>
      `;
    }

    function renderNovelView() {
      const cards = (catalog.novel || [])
        .map((item) => {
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
          return `
            <article class="ph-entry-card is-novel-card" id="novel-${escapeHtml(
              item.id
            )}">
              <div class="ph-entry-top">
                <div class="ph-entry-year-row">
                  <span class="ph-novel-badge">${escapeHtml(item.badge || "First-Party Novel Technique")}</span>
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
              ${renderPerfCompare(item.impact)}
            </article>
          `;
        })
        .join("");

      return `
        ${catalog.novel_intro_html || ""}
        <div class="ph-entry-list">${cards}</div>
      `;
    }

    function renderActiveViewHtml() {
      if (state.view === "foundations") return renderFoundationsView();
      if (state.view === "novel") return renderNovelView();
      return renderChronologyView();
    }

    // Build shell once so the right-hand PDF.js iframe is NEVER destroyed when
    // toggling tabs or filtering cards on the left!
    host.innerHTML = `
      <div class="ph-research-workspace${
        startWithPrimedReader ? "" : " is-reader-closed"
      }" id="phr-workspace">
        <div class="ph-research-left" id="phr-left">
          <header class="ph-research-hero">
            <div class="ph-research-hero-top">
              <div>
                <div class="ph-research-eyebrow">PerfectHash Literature, Forensic Code Audits &amp; Empirical Synthesis</div>
                <h1 class="ph-research-title">Research, Lineage &amp; Novel Contributions</h1>
                <p class="ph-research-subtitle">${catalog.hero_subtitle_html}</p>
              </div>
              <button type="button" id="phr-reopen" class="ph-reader-reopen-btn" ${
                startWithPrimedReader ? "hidden" : ""
              }>Show Document Reader</button>
            </div>
          </header>

          <div class="ph-reader-tip-callout ph-mobile-reader-tip" role="note">
            <div class="ph-reader-tip-text">
              <strong>Inline Reader Available:</strong> Tap any underlined paper title, <code>Read PDF</code> badge, page citation, or <code>Code Exhibit</code> pill to open the viewer right on this page.
            </div>
          </div>

          <div class="ph-research-kpis">
            ${(catalog.kpis || [])
              .map(
                (k) => `
              <div class="ph-research-kpi">
                <div class="ph-research-kpi-val">${k.value_html}</div>
                <div class="ph-research-kpi-lbl">${k.label_html}</div>
              </div>
            `
              )
              .join("")}
          </div>

          <div class="ph-view-tabs" role="tablist" aria-label="Research views">
            <button type="button" role="tab" class="ph-view-tab" data-phr-view="chronology" aria-selected="${
              state.view === "chronology"
            }">
              <span class="ph-view-tab-title">1. Chronological Progression <span class="ph-view-tab-count">${
                (catalog.chronology || []).length
              }</span></span>
              <span class="ph-view-tab-sub">1960–2026 papers, repos, hash mixers &amp; forward lineage</span>
            </button>
            <button type="button" role="tab" class="ph-view-tab" data-phr-view="foundations" aria-selected="${
              state.view === "foundations"
            }">
              <span class="ph-view-tab-title">2. What We Build Upon <span class="ph-view-tab-count">${
                (catalog.foundations || []).length
              }</span></span>
              <span class="ph-view-tab-sub">Foundations, forensic autopsies, benchmarks &amp; exit-ramps</span>
            </button>
            <button type="button" role="tab" class="ph-view-tab" data-phr-view="novel" aria-selected="${
              state.view === "novel"
            }">
              <span class="ph-view-tab-title">3. Novel Contributions <span class="ph-view-tab-count">${
                (catalog.novel || []).length
              }</span></span>
              <span class="ph-view-tab-sub">First-party techniques in PerfectHash with no known prior art</span>
            </button>
          </div>

          <div id="phr-view-body">${renderActiveViewHtml()}</div>
        </div>

        <div id="phr-resizer" class="ph-reader-resizer" role="separator" tabindex="0" aria-label="Resize inline document reader" aria-orientation="vertical" aria-controls="ph-source-reader" aria-valuemin="26" aria-valuemax="70" aria-valuenow="48" title="Drag to resize; Left/Right arrows adjust width; Home resets to 48%"></div>

        <section id="ph-source-reader" class="ph-source-reader" role="complementary" aria-label="Inline document and source viewer" ${
          startWithPrimedReader ? "" : "hidden"
        }>
          <div class="ph-reader-toolbar">
            <div class="ph-reader-heading">
              <span id="phr-reader-eyebrow" class="ph-reader-eyebrow">Inline Paper &amp; Code Viewer</span>
              <span id="phr-reader-label" class="ph-reader-title" aria-live="polite">Ready &middot; select a paper, page citation, or code exhibit</span>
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
                <h2 class="ph-reader-empty-title">Click any paper, page citation, or code exhibit on the left</h2>
                <div class="ph-reader-empty-body">
                  <p>Nothing is loaded yet. Click an underlined paper title, a <code>Read PDF</code> badge, or a page-pinned citation (such as <code>p. 4</code>) to open the primary PDF right here at that exact page.</p>
                  <p>Selecting a <code>Code Exhibit</code> pill opens syntax-highlighted source and forensic notes side by side with the timeline, keeping your left-column scroll position anchored as you browse.</p>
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

    const workspace = host.querySelector("#phr-workspace");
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
        if (rect.bottom > 72 && rect.top < window.innerHeight) {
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
      const app = doc.defaultView.PDFViewerApplication;
      if (!app) return;
      // Initialization can finish after the iframe's load event. Ignore the
      // temporary first page while PDF.js is applying the requested fragment.
      app.initializedPromise.then(() => {
        app.eventBus.on("pagechanging", ({ pageNumber }) => {
          const source = state.readerSource;
          if (!source?.paper || doc !== frame.contentDocument || !app.isInitialViewSet ||
              pageNumber === source.page || !Number.isInteger(pageNumber)) return;
          source.page = paperPage(source.paper, pageNumber);
          const href = paperHref(source.paper, source.page);
          state.currentSourceHref = new URL(href, window.location.href).href;
          state.currentOpenHref = normalizePaneTarget(href).viewerHref;
          state.currentViewerSrc = state.currentOpenHref;
          openSepLink.href = state.currentOpenHref;
          markActiveLinks(state.currentSourceHref);
          syncUrlState();
        });
      }, () => { /* Keep the requested citation if the viewer fails to load. */ });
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
      // Sync current Quarto theme into embedded Code Exhibit
      doc.documentElement.setAttribute("data-theme", currentTheme());
      // Route any PDF clicks inside embedded HTML exhibits directly to this reader
      // instead of opening a nested viewer or navigating away.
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

    function openSourceInReader(rawHref, label, triggerEl = null) {
      const norm = normalizePaneTarget(rawHref);
      if (!norm) return false;

      activeSourceEl = triggerEl || activeSourceEl;
      state.hasLoadedAnySource = true;
      state.currentLabel = label;
      state.currentKind = norm.kind;
      state.currentOpenHref = norm.viewerHref;
      state.currentRawPdfHref = norm.rawPdfHref;

      // Use the actual destination, including PDF links inside HTML exhibits.
      // In that case the trigger in the parent still points at the exhibit.
      state.currentSourceHref = new URL(rawHref, window.location.href).href;
      state.currentShareHref = norm.viewerHref;
      state.readerSource = null;
      const target = new URL(norm.rawPdfHref || norm.viewerHref, norm.viewerHref);
      const paper = target.pathname.match(/\/papers\/([\w-]+)\.pdf$/i)?.[1];
      const exhibit = target.pathname.match(/\/exhibits\/([\w-]+)\.html$/i)?.[1];
      if (paper && Object.hasOwn(papersById, paper)) {
        const page = new URLSearchParams(norm.hash.slice(1)).get("page");
        state.readerSource = { paper, page: paperPage(paper, page) };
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

      // Fast same-PDF page jump: update only the iframe location.hash when the
      // underlying ?file= PDF is already loaded in Mozilla PDF.js!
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
      if (preserveSearchFocus) {
        const activeInp = viewBody.querySelector("#phr-search");
        if (activeInp) caretPos = activeInp.selectionStart;
      }
      viewBody.innerHTML = renderActiveViewHtml();
      host.querySelectorAll("[data-phr-view]").forEach((tab) => {
        tab.setAttribute(
          "aria-selected",
          String(tab.getAttribute("data-phr-view") === state.view)
        );
      });
      bindViewListeners();
      if (state.currentSourceHref) markActiveLinks(state.currentSourceHref);
      if (preserveSearchFocus) {
        const nextInp = viewBody.querySelector("#phr-search");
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
      let needsRender = false;
      if (state.view !== targetView) {
        state.view = targetView;
        needsRender = true;
      }
      if (targetView === "chronology") {
        const targetItem = entriesById[entryId];
        if (targetItem && !matchesFilters(targetItem)) {
          state.era = "all";
          state.topic = "all";
          state.contract = "all";
          state.query = "";
          needsRender = true;
        }
      } else if (targetView === "foundations" && state.pillar !== "all" && state.pillar !== entryId) {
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

      viewBody.querySelectorAll("[data-phr-sota-tab]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.sotaContract = btn.getAttribute("data-phr-sota-tab") || "all";
          updateViewDom(false);
        });
      });

      viewBody.querySelectorAll("[data-phr-pillar]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.pillar = btn.dataset.phrPillar;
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
    }

    // Tab switching
    host.querySelectorAll("[data-phr-view]").forEach((tab) => {
      tab.addEventListener("click", () => {
        const nextView = tab.getAttribute("data-phr-view");
        if (!nextView || nextView === state.view) return;
        state.view = nextView;
        updateViewDom(false);
      });
    });

    // Delegated click handling for inline source links, lineage jumps, view jumps, and code copy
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
        } else {
          state.view = v;
          updateViewDom(false);
        }
        return;
      }

      // Intercept only plain primary clicks on same-origin data-source links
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
        setReaderWidth(48);
      } else {
        const delta = ev.key === "ArrowLeft" ? 2 : -2;
        setReaderWidth(state.readerWidthPct + delta);
      }
    });

    // Propagate live Quarto dark/light theme toggles to any open Code Exhibit iframe
    const themeObs = new MutationObserver(() => {
      if (state.currentKind === "html" && frame.contentWindow) {
        try {
          frame.contentWindow.postMessage(
            { phTheme: currentTheme() },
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

    // Honor doc=<id> for both papers and exhibits, plus legacy exhibit=<id>.
    const width = Number(params.get("readerWidth"));
    if (width && Number.isFinite(width)) setReaderWidth(width, false);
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
      const knownExhibit = catalog.quick_exhibits?.some(matches) ||
        catalog.chronology?.some((item) =>
          item.primary_exhibit_id === initExhibit || item.citations?.some(matches)) ||
        catalog.foundations?.some((pillar) => pillar.citations?.some(matches)) ||
        catalog.novel?.some((item) => item.closest_prior_citations?.some(matches));
      if (knownExhibit) {
        openSourceInReader(exhibitHref(initExhibit), `Code Exhibit · ${initExhibit}`);
      }
    }

    if (window.location.hash && window.location.hash.length > 1) {
      const targetEl = document.getElementById(window.location.hash.slice(1));
      if (targetEl) {
        setTimeout(() => targetEl.scrollIntoView({ block: "start" }), 60);
      }
    }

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
