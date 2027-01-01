// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
// Interactive Benchmarks & SOTA Performance Explorer (/benchmarks/)

(function () {
  "use strict";

  const CURATED_HASHES = [
    { key: "MultiplyShiftRX", short: "MSRX", desc: "Symmetric 32-bit multiply + shared right shift per vertex leg (no AND mask)" },
    { key: "MultiplyShiftR", short: "MSR", desc: "Symmetric 32-bit multiply + per-leg right shift + vertex mask / FastRange" },
    { key: "XorShiftMultiplyRX", short: "XSMRX", desc: "Symmetric bitwise XOR-shift + 32-bit multiply + shared right shift per leg" },
    { key: "Mulshrolate2RX", short: "M2RX", desc: "Symmetric 32-bit multiply + rotate-right + shared right shift (1 multiply + 1 rotate per leg)" },
    { key: "MultiplyXorShiftMultiplyRX", short: "MXSMRX", desc: "Symmetric 2-multiply XOR-shift mixer per leg (multiply, XOR-shift, multiply, right shift)" },
    { key: "Mulshrolate4RX", short: "M4RX", desc: "Symmetric 2-multiply rotate mixer per leg (multiply, rotate-right, multiply, right shift)" },
  ];

  const SERIES_COLORS = [
    "var(--phb-series-1)",
    "var(--phb-series-2)",
    "var(--phb-series-3)",
    "var(--phb-series-4)",
    "var(--phb-series-5)",
    "var(--phb-series-6)",
    "var(--phb-series-7)",
  ];

  const FAMILY_COLORS = {
    "AMD x86-64": "var(--phb-series-5)",
    "Intel x86-64": "var(--phb-series-1)",
    "Apple Silicon": "var(--phb-series-3)",
    ARM64: "var(--phb-series-2)",
    "NVIDIA GPU": "var(--phb-series-2)",
    "x86-64": "var(--phb-series-6)",
  };

  function esc(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function stripHtml(val) {
    return String(val == null ? "" : val)
      .replace(/<[^>]+>/g, "")
      .replace(/&amp;/g, "&")
      .replace(/&lt;/g, "<")
      .replace(/&gt;/g, ">")
      .replace(/&quot;/g, '"')
      .replace(/&#39;/g, "'")
      .replace(/&ndash;/g, "\u2013")
      .replace(/&mdash;/g, "\u2014")
      .replace(/&times;/g, "\u00d7")
      .replace(/&mu;/g, "\u00b5")
      .replace(/\s+/g, " ")
      .trim();
  }

  function fmtArch(arch, compact) {
    const a = String(arch || "").toLowerCase();
    if (a === "x86_64" || a === "amd64" || a === "x64") {
      return compact ? "x64" : "x86-64";
    }
    if (a === "aarch64" || a === "arm64") {
      return "ARM64";
    }
    return String(arch || "");
  }

  function shortOs(os) {
    const s = String(os || "");
    if (s === "Windows") return "Win";
    return s;
  }

  function hwDisplayName(hwCatalog, hwId, fallback) {
    const hw = hwId && hwCatalog ? hwCatalog[hwId] : null;
    return (hw && hw.name) || fallback || hwId || "";
  }

  function hwShortName(hwCatalog, hwId, fallback) {
    const hw = hwId && hwCatalog ? hwCatalog[hwId] : null;
    if (hw && hw.short_name) return hw.short_name;
    return String(fallback || "")
      .replace(/^(?:AMD Ryzen |AMD |Intel |NVIDIA |Apple |ARM |Broadcom )/i, "")
      .trim();
  }

  function appendAxisSuffix(base, suffix) {
    const b = String(base || "").trim();
    if (!suffix) return b;
    const m = b.match(/^(.*)\(([^()]+)\)$/);
    if (m) {
      return `${m[1]}(${m[2].trim()} \u00b7 ${suffix})`;
    }
    return `${b} (${suffix})`;
  }

  function formatBarAxisLabel(hwCatalog, hwId, fallback, suffix, maxChars) {
    const limit = maxChars || 34;
    const full = appendAxisSuffix(hwDisplayName(hwCatalog, hwId, fallback), suffix);
    if (full.length <= limit) return full;
    const shortBase = hwShortName(hwCatalog, hwId, fallback);
    const compact = appendAxisSuffix(shortBase, suffix);
    if (compact.length <= limit) return compact;
    const suf = suffix ? ` (${suffix})` : "";
    const budget = Math.max(6, limit - suf.length);
    return `${shortBase.slice(0, budget - 1).trimEnd()}\u2026${suf}`;
  }

  function wrapAxisWords(label, maxLineChars) {
    const s = String(label || "").trim();
    if (!s || s.length <= maxLineChars) return [s];
    const words = s.split(/\s+/);
    if (words.length === 1) {
      const hy = s.indexOf("-");
      if (hy > 2 && hy + 1 < s.length && hy + 1 <= maxLineChars) {
        const p1 = s.slice(0, hy + 1);
        const p2 = s.slice(hy + 1);
        return [
          p1,
          p2.length > maxLineChars ? p2.slice(0, maxLineChars - 1) + "\u2026" : p2,
        ];
      }
      return [s.slice(0, maxLineChars - 1) + "\u2026"];
    }
    let bestSplit = 1;
    let bestScore = Infinity;
    for (let i = 1; i < words.length; i++) {
      const l1 = words.slice(0, i).join(" ");
      const l2 = words.slice(i).join(" ");
      const over =
        Math.max(0, l1.length - maxLineChars) * 10 +
        Math.max(0, l2.length - maxLineChars) * 10;
      const diff = Math.abs(l1.length - l2.length) + over;
      if (diff < bestScore) {
        bestScore = diff;
        bestSplit = i;
      }
    }
    let line1 = words.slice(0, bestSplit).join(" ");
    let line2 = words.slice(bestSplit).join(" ");
    if (line1.length > maxLineChars + 1) {
      line1 = line1.slice(0, maxLineChars) + "\u2026";
    }
    if (line2.length > maxLineChars + 1) {
      line2 = line2.slice(0, maxLineChars) + "\u2026";
    }
    return [line1, line2];
  }

  function resolveSotaHwId(hwStr, hwCatalog, preferKind) {
    if (!hwStr || !hwCatalog) return "";
    const label = String(hwStr).trim().toLowerCase();
    for (const hw of Object.values(hwCatalog)) {
      if (preferKind && hw.kind !== preferKind) continue;
      if (hw.aliases.some((name) => name.toLowerCase() === label)) return hw.id;
    }
    return "";
  }

  function fmtNum(val, digits) {
    if (val == null || Number.isNaN(Number(val))) return "\u2014";
    return Number(val).toFixed(digits == null ? 2 : digits);
  }

  function fmtKeys(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(n % 1e9 === 0 ? 0 : 1) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(n % 1e6 === 0 ? 0 : 1) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(n % 1e3 === 0 ? 0 : 1) + "K";
    return String(n);
  }

  function fmtUsd(val) {
    if (val == null || Number.isNaN(Number(val))) return "\u2014";
    const n = Number(val);
    if (n >= 1000) return `$${(n / 1000).toFixed(n % 1000 === 0 ? 0 : 1)}K`;
    return `$${n}`;
  }

  function isDark() {
    return (
      document.body.classList.contains("quarto-dark") ||
      document.documentElement.getAttribute("data-bs-theme") === "dark"
    );
  }

  function heatStyle(val, min, max, better) {
    if (val == null || Number.isNaN(Number(val)) || min == null || max == null) {
      return "";
    }
    const span = max - min;
    let t = span <= 1e-9 ? 0.5 : (Number(val) - min) / span;
    t = Math.max(0, Math.min(1, t));
    const score = better === "higher" ? t : 1 - t;
    const dark = isDark();
    let r, g, b, alpha;
    if (score >= 0.5) {
      const u = (score - 0.5) * 2;
      r = Math.round(245 + (16 - 245) * u);
      g = Math.round(158 + (185 - 158) * u);
      b = Math.round(11 + (129 - 11) * u);
      alpha = dark ? 0.24 : 0.17;
    } else {
      const u = score * 2;
      r = Math.round(244 + (245 - 244) * u);
      g = Math.round(63 + (158 - 63) * u);
      b = Math.round(94 + (11 - 94) * u);
      alpha = dark ? 0.23 : 0.16;
    }
    return `background:rgba(${r},${g},${b},${alpha});`;
  }

  // Shared floating tooltip singleton
  let tooltipEl = null;
  function getTooltip() {
    if (!tooltipEl) {
      tooltipEl = document.createElement("div");
      tooltipEl.className = "phb-tooltip";
      tooltipEl.setAttribute("role", "tooltip");
      document.body.appendChild(tooltipEl);
    }
    return tooltipEl;
  }

  function showTooltip(evt, spec) {
    const el = getTooltip();
    const subHtml = spec.sub
      ? `<div class="phb-tooltip-sub">${esc(spec.sub)}</div>`
      : "";
    const rowsHtml = (spec.rows || [])
      .map(
        ([k, v]) =>
          `<div class="phb-tooltip-row"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`
      )
      .join("");
    const narrHtml = spec.narrative
      ? `<div class="phb-tooltip-narrative">${esc(spec.narrative)}</div>`
      : "";
    const hintHtml = spec.hint
      ? `<div class="phb-tooltip-hint">${esc(spec.hint)}</div>`
      : "";
    el.innerHTML = `<div class="phb-tooltip-title">${esc(spec.title || "")}</div>${subHtml}${rowsHtml}${narrHtml}${hintHtml}`;
    el.classList.add("is-visible");
    moveTooltip(evt);
  }

  function moveTooltip(evt) {
    const el = getTooltip();
    const pad = 14;
    const w = el.offsetWidth || 280;
    const h = el.offsetHeight || 120;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + w + 8 > window.innerWidth) x = Math.max(8, evt.clientX - w - pad);
    if (y + h + 8 > window.innerHeight) y = Math.max(8, evt.clientY - h - pad);
    el.style.left = x + "px";
    el.style.top = y + "px";
  }

  function hideTooltip() {
    if (tooltipEl) tooltipEl.classList.remove("is-visible");
  }

  function buildHwTooltipSpec(hwCatalog, hwId, fallbackTitle, extraRows, showClickHint) {
    const hw = hwId && hwCatalog ? hwCatalog[hwId] : null;
    if (!hw) {
      return { title: fallbackTitle || "", rows: extraRows || [] };
    }
    const subParts = [
      hw.architecture,
      hw.release_year ? `Released ${hw.release_year}` : "",
      hw.msrp_label && hw.msrp_label !== "\u2014"
        ? `${hw.msrp_label} (${hw.msrp_scope || "approx. MSRP"})`
        : "",
    ].filter(Boolean);

    const specRows = [];
    if (hw.cores_spec) specRows.push(["Cores", hw.cores_spec]);
    if (hw.clock_spec) specRows.push(["Clocks", hw.clock_spec]);
    if (hw.cache_spec) specRows.push(["Cache", hw.cache_spec]);
    if (hw.isa_spec) specRows.push(["ISA", hw.isa_spec]);
    if (hw.memory_tdp) specRows.push(["Memory / TDP", hw.memory_tdp]);

    const mergedRows = [...(extraRows || []), ...specRows];
    return {
      title: fallbackTitle || hw.name,
      sub: subParts.join(" \u00b7 "),
      rows: mergedRows,
      narrative: hw.narrative || "",
      hint: showClickHint ? "Click to open full Hardware Catalog profile \u2192" : "",
    };
  }

  function bindTooltips(root, hwCatalog) {
    root.querySelectorAll("[data-tip-title], [data-hw-id]").forEach((node) => {
      node.addEventListener("mouseenter", (e) => {
        let rows = [];
        try {
          rows = JSON.parse(node.getAttribute("data-tip-rows") || "[]");
        } catch (_) {
          rows = [];
        }
        const hwId = node.getAttribute("data-hw-id");
        const title = node.getAttribute("data-tip-title") || "";
        if (hwId && hwCatalog && hwCatalog[hwId]) {
          const isClickable = node.hasAttribute("data-hw-jump");
          showTooltip(e, buildHwTooltipSpec(hwCatalog, hwId, title, rows, isClickable));
        } else {
          showTooltip(e, { title, rows });
        }
      });
      node.addEventListener("mousemove", moveTooltip);
      node.addEventListener("mouseleave", (event) => {
        if (!event.relatedTarget || !node.closest("tr[data-hw-id]")?.contains(event.relatedTarget)) hideTooltip();
      });
    });
  }

  // ==========================================================================
  // SVG Chart Primitives (Zero External Dependencies)
  // ==========================================================================

  function niceMax(val) {
    if (!val || val <= 0) return 1;
    const exp = Math.pow(10, Math.floor(Math.log10(val)));
    const frac = val / exp;
    const nice = frac <= 1 ? 1 : frac <= 1.5 ? 1.5 : frac <= 2 ? 2 : frac <= 3 ? 3 : frac <= 5 ? 5 : 10;
    return nice * exp;
  }

  function renderHorizontalBarChart(items, opts) {
    if (!items.length) return `<div class="phb-empty">No matching measurements for current filter.</div>`;
    const width = opts.width || 1120;
    const preparedLabels = items.map((item) =>
      item.label.length > 36 ? item.label.slice(0, 35) + "\u2026" : item.label
    );
    const maxChars = Math.max(...preparedLabels.map((s) => s.length), 10);
    const minPadL = opts.padL != null ? opts.padL : 140;
    const padL = Math.max(minPadL, Math.min(325, Math.ceil(maxChars * 6.35) + 20));
    const padR = opts.padR || 95;
    const padT = 14;
    const padB = 32;
    const rowH = opts.rowH || 23;
    const barH = Math.max(11, rowH - 8);
    const height = padT + padB + items.length * rowH;
    const plotW = width - padL - padR;
    const maxVal = niceMax(Math.max(...items.map((d) => d.value)));
    const ticks = opts.ticks || 5;

    let svg = `<svg class="phb-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(opts.ariaLabel || "Bar chart")}">`;
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const x = padL + frac * plotW;
      const tv = maxVal * frac;
      svg += `<line class="phb-grid-line" x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${height - padB}"/>`;
      svg += `<text x="${x.toFixed(1)}" y="${height - padB + 15}" text-anchor="middle">${esc(opts.tickFmt ? opts.tickFmt(tv) : fmtNum(tv, opts.digits == null ? 2 : opts.digits))}</text>`;
    }
    svg += `<line class="phb-axis-line" x1="${padL}" y1="${padT}" x2="${padL}" y2="${height - padB}"/>`;
    if (opts.xLabel) {
      svg += `<text x="${(padL + plotW / 2).toFixed(1)}" y="${height - 3}" text-anchor="middle">${esc(opts.xLabel)}</text>`;
    }

    items.forEach((item, idx) => {
      const y = padT + idx * rowH;
      const bw = Math.max(2, (item.value / maxVal) * plotW);
      const label = preparedLabels[idx];
      const tipRows = esc(JSON.stringify(item.tipRows || []));
      const tipTitle = esc(item.tipTitle || item.label);
      const hwAttr = item.hwId
        ? ` data-hw-id="${esc(item.hwId)}" data-hw-jump="${esc(item.hwId)}"`
        : "";
      const hasTip = Boolean(item.hwId || item.tipTitle || (item.tipRows && item.tipRows.length));
      const grpCls = item.hwId ? ' class="phb-svg-hw-group"' : "";
      const grpTip = hasTip ? ` data-tip-title="${tipTitle}" data-tip-rows="${tipRows}"${hwAttr}` : "";
      svg += `<g${grpCls}${grpTip}>`;
      if (hasTip) {
        svg += `<rect x="2" y="${y.toFixed(1)}" width="${(padL - 4).toFixed(1)}" height="${rowH}" fill="transparent"/>`;
      }
      svg += `<text class="phb-svg-label" x="${padL - 10}" y="${(y + rowH / 2 + 3.5).toFixed(1)}" text-anchor="end">${esc(label)}</text>`;
      svg += `</g>`;
      svg += `<rect class="phb-bar" x="${padL}" y="${(y + (rowH - barH) / 2).toFixed(1)}" width="${bw.toFixed(1)}" height="${barH}" rx="3.5" fill="${item.color || SERIES_COLORS[0]}" data-tip-title="${tipTitle}" data-tip-rows="${tipRows}"${hwAttr}/>`;
      svg += `<text class="phb-svg-val" x="${(padL + bw + 7).toFixed(1)}" y="${(y + rowH / 2 + 3.5).toFixed(1)}">${esc(item.valueLabel)}</text>`;
    });

    svg += `</svg>`;
    return `<div class="phb-chart-wrap">${svg}</div>`;
  }

  function renderGroupedBarChart(groups, seriesDefs, opts) {
    if (!groups.length) return `<div class="phb-empty">No matching data.</div>`;
    const width = opts.width || 880;
    const padR = 18;
    const padT = 18;
    const allVals = [];
    groups.forEach((g) => {
      seriesDefs.forEach((s) => {
        const v = g.values[s.key];
        if (v != null && v > 0) allVals.push(v);
      });
    });
    const maxVal = niceMax(Math.max(...allVals, 1));
    const ticks = 4;
    const yDigits = opts.digits == null ? 2 : opts.digits;
    const yTickStrs = [];
    for (let i = 0; i <= ticks; i++) {
      yTickStrs.push(fmtNum(maxVal * (i / ticks), yDigits));
    }
    const maxTickChars = Math.max(...yTickStrs.map((s) => s.length), 4);
    const padL = Math.max(58, Math.ceil(maxTickChars * 6.5) + 30);
    const plotW = width - padL - padR;
    const gw = plotW / groups.length;
    const maxCharsPerLine = Math.max(9, Math.floor((gw - 10) / 5.85));
    const wrappedLabels = groups.map((g) => wrapAxisWords(g.label, maxCharsPerLine));
    const hasTwoLines = wrappedLabels.some((lines) => lines.length > 1);
    const hasSubLabels = groups.some((g) => Boolean(g.subLabel));
    const padB = hasTwoLines
      ? hasSubLabels
        ? 68
        : 54
      : hasSubLabels
        ? 56
        : 42;
    const baseHeight = opts.height || 305;
    const height = baseHeight + Math.max(0, padB - 56);
    const plotH = height - padT - padB;

    let svg = `<svg class="phb-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(opts.ariaLabel || "Grouped bar chart")}">`;
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const y = padT + plotH - frac * plotH;
      const tv = maxVal * frac;
      svg += `<line class="phb-grid-line" x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}"/>`;
      svg += `<text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${esc(fmtNum(tv, opts.digits == null ? 2 : opts.digits))}</text>`;
    }
    svg += `<line class="phb-axis-line" x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}"/>`;
    if (opts.yLabel) {
      svg += `<text x="14" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90 14 ${(padT + plotH / 2).toFixed(1)})">${esc(opts.yLabel)}</text>`;
    }

    const innerPad = gw * 0.14;
    const availW = gw - innerPad * 2;
    const bw = Math.max(6, Math.min(24, availW / seriesDefs.length - 3));
    const clusterW = bw * seriesDefs.length + 3 * (seriesDefs.length - 1);

    groups.forEach((g, gIdx) => {
      const cx = padL + gIdx * gw + gw / 2;
      const startX = cx - clusterW / 2;
      const hwAttr = g.hwId
        ? ` data-hw-id="${esc(g.hwId)}" data-hw-jump="${esc(g.hwId)}"`
        : "";
      const groupSummaryRows = [];
      seriesDefs.forEach((s, sIdx) => {
        const val = g.values[s.key];
        if (val == null) return;
        const valStr = `${fmtNum(val, opts.digits == null ? 3 : opts.digits)} ${opts.unit || ""}`.trim();
        groupSummaryRows.push([s.label, valStr]);
        const bh = Math.max(2, (val / maxVal) * plotH);
        const x = startX + sIdx * (bw + 3);
        const y = padT + plotH - bh;
        const tipRows = esc(
          JSON.stringify([
            [s.label, valStr],
            ...(g.extraTip || []),
          ])
        );
        svg += `<rect class="phb-bar" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${s.color}" data-tip-title="${esc(g.fullLabel || g.label)}" data-tip-rows="${tipRows}"${hwAttr}/>`;
      });

      const lines = wrappedLabels[gIdx];
      const axisTipRows = esc(JSON.stringify([...groupSummaryRows, ...(g.extraTip || [])]));
      const grpCls = g.hwId ? ' class="phb-svg-hw-group"' : "";
      svg += `<g${grpCls} data-tip-title="${esc(g.fullLabel || g.label)}" data-tip-rows="${axisTipRows}"${hwAttr}>`;
      svg += `<rect x="${(padL + gIdx * gw + 2).toFixed(1)}" y="${(padT + plotH + 2).toFixed(1)}" width="${Math.max(8, gw - 4).toFixed(1)}" height="${(padB - 4).toFixed(1)}" fill="transparent"/>`;
      lines.forEach((ln, lIdx) => {
        const ly = padT + plotH + 15 + lIdx * 12;
        svg += `<text class="phb-svg-label" x="${cx.toFixed(1)}" y="${ly}" text-anchor="middle">${esc(ln)}</text>`;
      });
      if (g.subLabel) {
        const sy = padT + plotH + 15 + lines.length * 12;
        svg += `<text class="phb-svg-sublabel" x="${cx.toFixed(1)}" y="${sy}" text-anchor="middle">${esc(g.subLabel)}</text>`;
      }
      svg += `</g>`;
    });

    svg += `</svg>`;
    const legend = `<div class="phb-legend">${seriesDefs
      .map(
        (s) =>
          `<span class="phb-legend-item"><span class="phb-legend-swatch" style="background:${s.color}"></span>${esc(s.label)}</span>`
      )
      .join("")}</div>`;
    return `${legend}<div class="phb-chart-wrap">${svg}</div>`;
  }

  function renderScatterChart(points, opts) {
    if (!points.length) return `<div class="phb-empty">No matching points.</div>`;
    const width = opts.width || 780;
    const height = opts.height || 305;
    const padR = 32;
    const padT = 22;
    const padB = 44;
    const plotH = height - padT - padB;

    const logX = Boolean(opts.logX);
    const logY = Boolean(opts.logY);
    const xs = points.map((p) => p.x).filter((v) => v != null && (!logX || v > 0));
    const ys = points.map((p) => p.y).filter((v) => v != null && (!logY || v > 0));
    if (!xs.length || !ys.length) return `<div class="phb-empty">Insufficient data for scatter plot.</div>`;

    const minX = opts.minX != null ? opts.minX : logX ? Math.pow(10, Math.floor(Math.log10(Math.min(...xs)))) : Math.min(0, Math.min(...xs));
    const maxX = opts.maxX != null ? opts.maxX : logX ? Math.pow(10, Math.ceil(Math.log10(Math.max(...xs)))) : niceMax(Math.max(...xs) * 1.08);
    const minY = logY ? Math.pow(10, Math.floor(Math.log10(Math.min(...ys)))) : 0;
    const maxY = logY ? Math.pow(10, Math.ceil(Math.log10(Math.max(...ys)))) : niceMax(Math.max(...ys) * 1.12);

    const yTickStrs = [];
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const tv = logY ? Math.pow(10, Math.log10(minY) + frac * (Math.log10(maxY) - Math.log10(minY))) : minY + frac * (maxY - minY);
      yTickStrs.push(opts.yFmt ? opts.yFmt(tv) : fmtNum(tv, opts.yDigits == null ? 1 : opts.yDigits));
    }
    const maxYChars = Math.max(...yTickStrs.map((s) => s.length), 4);
    const padL = Math.max(60, Math.ceil(maxYChars * 6.5) + 30);
    const plotW = width - padL - padR;

    const sx = (v) => {
      if (logX) {
        const t = (Math.log10(v) - Math.log10(minX)) / Math.max(1e-6, Math.log10(maxX) - Math.log10(minX));
        return padL + t * plotW;
      }
      return padL + ((v - minX) / Math.max(1e-6, maxX - minX)) * plotW;
    };
    const sy = (v) => {
      if (logY) {
        const t = (Math.log10(v) - Math.log10(minY)) / Math.max(1e-6, Math.log10(maxY) - Math.log10(minY));
        return padT + plotH - t * plotH;
      }
      return padT + plotH - ((v - minY) / Math.max(1e-6, maxY - minY)) * plotH;
    };

    let svg = `<svg class="phb-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(opts.ariaLabel || "Scatter chart")}">`;

    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const y = padT + plotH - frac * plotH;
      const tv = logY ? Math.pow(10, Math.log10(minY) + frac * (Math.log10(maxY) - Math.log10(minY))) : minY + frac * (maxY - minY);
      svg += `<line class="phb-grid-line" x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}"/>`;
      svg += `<text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${esc(opts.yFmt ? opts.yFmt(tv) : fmtNum(tv, opts.yDigits == null ? 1 : opts.yDigits))}</text>`;
    }

    if (logX) {
      const lo = Math.round(Math.log10(minX));
      const hi = Math.round(Math.log10(maxX));
      for (let e = lo; e <= hi; e++) {
        const tv = Math.pow(10, e);
        const x = sx(tv);
        svg += `<line class="phb-grid-line" x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}"/>`;
        svg += `<text x="${x.toFixed(1)}" y="${padT + plotH + 15}" text-anchor="middle">${esc(opts.xFmt ? opts.xFmt(tv) : fmtKeys(tv))}</text>`;
      }
    } else if (opts.xTickValues) {
      opts.xTickValues.forEach((tv) => {
        const x = sx(tv);
        svg += `<line class="phb-grid-line" x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}"/>`;
        svg += `<text x="${x.toFixed(1)}" y="${padT + plotH + 15}" text-anchor="middle">${esc(opts.xFmt ? opts.xFmt(tv) : String(tv))}</text>`;
      });
    } else {
      for (let i = 0; i <= 5; i++) {
        const frac = i / 5;
        const x = padL + frac * plotW;
        const tv = minX + frac * (maxX - minX);
        svg += `<line class="phb-grid-line" x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}"/>`;
        svg += `<text x="${x.toFixed(1)}" y="${padT + plotH + 15}" text-anchor="middle">${esc(opts.xFmt ? opts.xFmt(tv) : fmtNum(tv, opts.xDigits == null ? 0 : opts.xDigits))}</text>`;
      }
    }

    svg += `<line class="phb-axis-line" x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}"/>`;
    svg += `<line class="phb-axis-line" x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}"/>`;
    if (opts.xLabel) svg += `<text x="${(padL + plotW / 2).toFixed(1)}" y="${height - 4}" text-anchor="middle">${esc(opts.xLabel)}</text>`;
    if (opts.yLabel) svg += `<text x="15" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90 15 ${(padT + plotH / 2).toFixed(1)})">${esc(opts.yLabel)}</text>`;

    if (opts.connectSeries) {
      const bySer = new Map();
      points.forEach((p) => {
        if (!bySer.has(p.series)) bySer.set(p.series, []);
        bySer.get(p.series).push(p);
      });
      bySer.forEach((arr) => {
        arr.sort((a, b) => a.x - b.x);
        if (arr.length < 2) return;
        const d = arr.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
        svg += `<path d="${d}" fill="none" stroke="${arr[0].color}" stroke-width="2.2" stroke-opacity="0.8"/>`;
      });
    }

    const placedBoxes = [];
    const validPts = [];
    points.forEach((p) => {
      if (p.x == null || p.y == null || (logX && p.x <= 0) || (logY && p.y <= 0)) return;
      const cx = sx(p.x);
      const cy = sy(p.y);
      const r = p.highlight ? 6.5 : 5;
      placedBoxes.push({ x1: cx - r - 2, y1: cy - r - 2, x2: cx + r + 2, y2: cy + r + 2 });
      validPts.push({ p, cx, cy, r });
    });

    function boxOverlapArea(a, b) {
      const ox = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
      const oy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
      return ox * oy;
    }

    validPts.forEach(({ p, cx, cy, r }) => {
      const tipRows = esc(JSON.stringify(p.tipRows || []));
      const hwAttr = p.hwId
        ? ` data-hw-id="${esc(p.hwId)}" data-hw-jump="${esc(p.hwId)}"`
        : "";
      if (p.highlight) {
        svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r + 3.2}" fill="none" stroke="${p.color}" stroke-width="1.5" stroke-opacity="0.5"/>`;
      }
      svg += `<circle class="phb-dot" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${p.color}" stroke="var(--phb-bg)" stroke-width="1.4" data-tip-title="${esc(p.tipTitle || p.label)}" data-tip-rows="${tipRows}"${hwAttr}/>`;
    });

    validPts.forEach(({ p, cx, cy }) => {
      if (!p.annotate) return;
      const txtW = p.annotate.length * 6.55 + 10;
      const txtH = 14.5;
      const prefDx = p.annotateDx != null ? p.annotateDx : 9;
      const prefDy = p.annotateDy != null ? p.annotateDy : 3.5;
      const prefAnchor = p.annotateAnchor || "start";
      const candidates = [
        { dx: prefDx, dy: prefDy, anchor: prefAnchor },
        { dx: 9, dy: 3.5, anchor: "start" },
        { dx: -9, dy: 3.5, anchor: "end" },
        { dx: 0, dy: -11, anchor: "middle" },
        { dx: 0, dy: 16, anchor: "middle" },
        { dx: 9, dy: -9, anchor: "start" },
        { dx: -9, dy: -9, anchor: "end" },
        { dx: 9, dy: 15, anchor: "start" },
        { dx: -9, dy: 15, anchor: "end" },
        { dx: 9, dy: -23, anchor: "start" },
        { dx: -9, dy: -23, anchor: "end" },
        { dx: 9, dy: 28, anchor: "start" },
        { dx: -9, dy: 28, anchor: "end" },
        { dx: 0, dy: -24, anchor: "middle" },
        { dx: 0, dy: 29, anchor: "middle" },
        { dx: 9, dy: -37, anchor: "start" },
        { dx: -9, dy: -37, anchor: "end" },
        { dx: 9, dy: 41, anchor: "start" },
        { dx: -9, dy: 41, anchor: "end" },
      ];
      let best = candidates[0];
      let bestCost = Infinity;
      for (const cand of candidates) {
        const tx = cx + cand.dx;
        const ty = cy + cand.dy;
        const x1 =
          cand.anchor === "end"
            ? tx - txtW
            : cand.anchor === "middle"
              ? tx - txtW / 2
              : tx;
        const box = { x1, y1: ty - txtH + 3, x2: x1 + txtW, y2: ty + 3 };
        let cost = 0;
        if (box.x1 < padL + 3) cost += (padL + 3 - box.x1) * 400;
        if (box.x2 > width - 4) cost += (box.x2 - (width - 4)) * 400;
        if (box.y1 < 3) cost += (3 - box.y1) * 400;
        if (box.y2 > padT + plotH - 3) cost += (box.y2 - (padT + plotH - 3)) * 500;
        for (const other of placedBoxes) {
          cost += boxOverlapArea(box, other) * 12;
        }
        if (cost < bestCost) {
          bestCost = cost;
          best = { ...cand, box };
          if (cost === 0) break;
        }
      }
      if (best.box) placedBoxes.push(best.box);
      const tipRows = esc(JSON.stringify(p.tipRows || []));
      const hwAttr = p.hwId
        ? ` data-hw-id="${esc(p.hwId)}" data-hw-jump="${esc(p.hwId)}"`
        : "";
      const lblCls = p.hwId ? "phb-svg-label phb-svg-hw-label" : "phb-svg-label";
      svg += `<text class="${lblCls}" x="${(cx + best.dx).toFixed(1)}" y="${(cy + best.dy).toFixed(1)}" text-anchor="${best.anchor}" data-tip-title="${esc(p.tipTitle || p.annotate)}" data-tip-rows="${tipRows}"${hwAttr}>${esc(p.annotate)}</text>`;
    });

    svg += `</svg>`;
    const legend = opts.legend
      ? `<div class="phb-legend">${opts.legend
          .map(
            (l) =>
              `<span class="phb-legend-item"><span class="phb-legend-swatch" style="background:${l.color};border-radius:999px"></span>${esc(l.label)}</span>`
          )
          .join("")}</div>`
      : "";
    return `${legend}<div class="phb-chart-wrap">${svg}</div>`;
  }

  function renderLineChart(seriesList, opts) {
    const validSeries = seriesList.filter((s) => s.points && s.points.length);
    if (!validSeries.length) return `<div class="phb-empty">No matching series.</div>`;
    const width = opts.width || 780;
    const height = opts.height || 300;
    const padR = 24;
    const padT = 18;
    const padB = 44;
    const plotH = height - padT - padB;

    const xCats = opts.xCategories || null;
    const allX = [];
    const allY = [];
    validSeries.forEach((s) => {
      s.points.forEach((p) => {
        if (p.x != null) allX.push(p.x);
        if (p.y != null) allY.push(p.y);
      });
    });
    const minX = xCats ? 0 : Math.min(...allX);
    const maxX = xCats ? Math.max(1, xCats.length - 1) : Math.max(...allX);
    const minY = 0;
    const maxY = niceMax(Math.max(...allY, 1) * 1.08);
    const yTickStrs = [];
    for (let i = 0; i <= 4; i++) {
      yTickStrs.push(fmtNum(minY + (i / 4) * (maxY - minY), opts.yDigits == null ? 1 : opts.yDigits));
    }
    const maxYChars = Math.max(...yTickStrs.map((s) => s.length), 4);
    const padL = Math.max(60, Math.ceil(maxYChars * 6.5) + 30);
    const plotW = width - padL - padR;

    const sx = (xVal) => {
      if (xCats) {
        const idx = xCats.indexOf(xVal);
        return padL + ((idx === -1 ? 0 : idx) / Math.max(1, xCats.length - 1)) * plotW;
      }
      return padL + ((xVal - minX) / Math.max(1e-6, maxX - minX)) * plotW;
    };
    const sy = (yVal) => padT + plotH - ((yVal - minY) / Math.max(1e-6, maxY - minY)) * plotH;

    let svg = `<svg class="phb-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(opts.ariaLabel || "Line chart")}">`;

    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const y = padT + plotH - frac * plotH;
      const tv = minY + frac * (maxY - minY);
      svg += `<line class="phb-grid-line" x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}"/>`;
      svg += `<text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${esc(fmtNum(tv, opts.yDigits == null ? 1 : opts.yDigits))}</text>`;
    }

    const tickVals = xCats || Array.from(new Set(allX)).sort((a, b) => a - b);
    const step = tickVals.length > 8 ? Math.ceil(tickVals.length / 7) : 1;
    tickVals.forEach((xv, i) => {
      if (i % step !== 0 && i !== tickVals.length - 1) return;
      const x = sx(xv);
      svg += `<line class="phb-grid-line" x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}"/>`;
      svg += `<text x="${x.toFixed(1)}" y="${padT + plotH + 15}" text-anchor="middle">${esc(opts.xFmt ? opts.xFmt(xv) : String(xv))}</text>`;
    });

    svg += `<line class="phb-axis-line" x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}"/>`;
    svg += `<line class="phb-axis-line" x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}"/>`;
    if (opts.xLabel) svg += `<text x="${(padL + plotW / 2).toFixed(1)}" y="${height - 4}" text-anchor="middle">${esc(opts.xLabel)}</text>`;
    if (opts.yLabel) svg += `<text x="15" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90 15 ${(padT + plotH / 2).toFixed(1)})">${esc(opts.yLabel)}</text>`;

    validSeries.forEach((s) => {
      const pts = s.points.slice().sort((a, b) => (xCats ? xCats.indexOf(a.x) - xCats.indexOf(b.x) : a.x - b.x));
      const d = pts.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
      svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.dashed ? 2 : 2.5}" ${s.dashed ? 'stroke-dasharray="6 4"' : ""}/>`;
      pts.forEach((p) => {
        const cx = sx(p.x);
        const cy = sy(p.y);
        const hwId = p.hwId || s.hwId || "";
        const hwAttr = hwId ? ` data-hw-id="${esc(hwId)}" data-hw-jump="${esc(hwId)}"` : "";
        const tipRows = esc(
          JSON.stringify([
            [opts.xTipLabel || "X", opts.xFmt ? opts.xFmt(p.x) : String(p.x)],
            [opts.yTipLabel || "Value", `${fmtNum(p.y, opts.yDigits == null ? 2 : opts.yDigits)} ${opts.unit || ""}`.trim()],
            ...(p.extraTip || []),
          ])
        );
        svg += `<circle class="phb-dot" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.2" fill="${s.color}" stroke="var(--phb-bg)" stroke-width="1.3" data-tip-title="${esc(s.label)}" data-tip-rows="${tipRows}"${hwAttr}/>`;
      });
    });

    svg += `</svg>`;
    const legend = `<div class="phb-legend">${validSeries
      .map((s) => {
        const hwAttr = s.hwId
          ? ` data-hw-id="${esc(s.hwId)}" data-hw-jump="${esc(s.hwId)}" data-tip-title="${esc(s.label)}"`
          : "";
        return `<span class="phb-legend-item"${hwAttr}><span class="phb-legend-swatch" style="background:${s.color}"></span>${esc(s.label)}</span>`;
      })
      .join("")}</div>`;
    return `${legend}<div class="phb-chart-wrap">${svg}</div>`;
  }

  // ==========================================================================
  // Reusable Sortable Heat-Mapped Table Builder
  // ==========================================================================

  function renderSortableTable(tableId, rows, columns, sortState) {
    const st = columns.some((c) => c.key === sortState[tableId]?.key) ? sortState[tableId] : { key: columns[0].key, dir: columns[0].defaultDir || "asc" };
    const colDef = columns.find((c) => c.key === st.key) || columns[0];

    const ranges = {};
    columns.forEach((c) => {
      if (!c.heat) return;
      const vals = rows
        .map((r) => (c.getValue ? c.getValue(r) : r[c.key]))
        .filter((v) => v != null && !Number.isNaN(Number(v)))
        .map(Number);
      if (vals.length) {
        ranges[c.key] = { min: Math.min(...vals), max: Math.max(...vals) };
      }
    });

    const sorted = rows.slice().sort((a, b) => {
      const va = colDef.getValue ? colDef.getValue(a) : a[colDef.key];
      const vb = colDef.getValue ? colDef.getValue(b) : b[colDef.key];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      let cmp = 0;
      if (typeof va === "number" && typeof vb === "number") {
        cmp = va - vb;
      } else {
        cmp = String(va).localeCompare(String(vb), undefined, { numeric: true });
      }
      return st.dir === "desc" ? -cmp : cmp;
    });

    const thead = columns
      .map((c) => {
        const isSorted = st.key === c.key;
        const arrow = isSorted ? (st.dir === "asc" ? "\u25B2" : "\u25BC") : "\u2195";
        const cls = [c.num ? "is-num" : "", c.sortable !== false ? "is-sortable" : "", isSorted ? "is-sorted" : ""]
          .filter(Boolean)
          .join(" ");
        const tipAttrs = c.tipTitle
          ? ` data-tip-title="${esc(c.tipTitle)}" data-tip-rows="${esc(JSON.stringify(c.tipRows || []))}"`
          : "";
        return `<th class="${cls}" data-sort-table="${esc(tableId)}" data-sort-key="${esc(c.key)}" data-sort-default="${esc(c.defaultDir || "asc")}"${tipAttrs}>${esc(c.label)}${c.sortable !== false ? `<span class="phb-sort-ind">${arrow}</span>` : ""}</th>`;
      })
      .join("");

    const tbody = sorted.length
      ? sorted
          .map((row) => {
            const trCls = row.is_perfecthash ? ' class="is-ph-row"' : "";
            const tds = columns
              .map((c) => {
                const rawVal = c.getValue ? c.getValue(row) : row[c.key];
                const cls = ` data-label="${esc(c.label)}"` + (c.num ? ' class="is-num"' : "");
                if (c.render) return `<td${cls}>${c.render(row, ranges[c.key])}</td>`;
                if (c.heat) {
                  if (rawVal == null) return `<td${cls}>\u2014</td>`;
                  const r = ranges[c.key];
                  const style = r ? heatStyle(rawVal, r.min, r.max, c.heat) : "";
                  const txt = c.fmt ? c.fmt(rawVal) : fmtNum(rawVal, c.digits == null ? 2 : c.digits);
                  return `<td${cls}><span class="phb-heat" style="${style}">${esc(txt)}</span></td>`;
                }
                if (c.num) {
                  return `<td${cls}>${esc(c.fmt ? c.fmt(rawVal) : fmtNum(rawVal, c.digits == null ? 2 : c.digits))}</td>`;
                }
                return `<td${cls}>${esc(rawVal == null ? "\u2014" : rawVal)}</td>`;
              })
              .join("");
            const link = row.hw_id ? ` data-hw-id="${esc(row.hw_id)}" data-hw-jump="${esc(row.hw_id)}" data-tip-title="${esc(row.hardware || row.gpu || row.cpu_model)}"` : "";
            return `<tr${trCls}${link}>${tds}</tr>`;
          })
          .join("")
      : `<tr><td colspan="${columns.length}" class="phb-empty">No rows match the current filter.</td></tr>`;

    return `<div class="phb-table-wrap" data-table="${esc(tableId)}"><table class="phb-table"><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table></div>`;
  }

  // ==========================================================================
  // Main App Controller
  // ==========================================================================

  function mountBenchmarksHub(container, data) {
    const hwCatalog = data.hardware_catalog || {};
    const hwList = Object.values(hwCatalog);

    const TABS = [
      { id: "overview", label: "Overview", count: data.leaderboard.length },
      { id: "scalar", label: "Scalar & JIT", count: data.scalar_jit.tiers.length },
      { id: "simd", label: "SIMD", count: data.simd_vector.hashkeys.length },
      { id: "solving", label: "Solving", count: "CPU+GPU" },
      { id: "gpu", label: "GPU", count: `${data.meta.gpu_count}` },
      { id: "sota", label: "SOTA & Limits", count: data.sota_matrix.length },
      { id: "usecases", label: "Use Cases", count: data.use_cases.length },
      { id: "hardware", label: "Hardware", count: hwList.length },
    ];

    const state = {
      tab: "overview",
      archFilter: "All",
      overviewMetric: "best_ns",
      overviewTableView: "summary",
      scaleCpu: data.leaderboard[0] ? `${data.leaderboard[0].cpu_model} (${data.leaderboard[0].os})` : "",
      solvingKeys: 10000000,
      solvingMetric: "mkeys_per_s",
      gpuFleetKeys: 10000000,
      gpuFleetMetric: "build_mkeys_s",
      buildKeys: 10000000,
      buildSolver: "link",
      buildUnit: "ms",
      buildPath: "device",
      localityKeys: 10000000,
      lookupFamily: "pilot",
      lookupMetric: "resident",
      lookupKeys: 10000000,
      hotKeys: 1000000,
      ucVerdict: "all",
      ucDomain: "All",
      ucSearch: "",
      hwKind: "all",
      hwSort: "perf",
      hwSearch: "",
      focusHw: "",
      sorts: {
        leaderboard: { key: "best_ns", dir: "asc" },
        leaderboard_hashes: { key: "best_ns", dir: "asc" },
        tiers: { key: "rawdog_simd_ns", dir: "asc" },
        hashkeys: { key: "best_ns", dir: "asc" },
        simd_widths: { key: "rawdog_x16_ns", dir: "asc" },
        gpu_fleet: { key: "build_mkeys_s", dir: "desc" },
      },
    };

    function hwNameCell(hwId, label, subLine, extraTipRows) {
      const hasHw = Boolean(hwId && hwCatalog[hwId]);
      const extraAttr = extraTipRows ? ` data-tip-rows="${esc(JSON.stringify(extraTipRows))}"` : "";
      const btn = hasHw
        ? `<button type="button" class="phb-hw-link" data-hw-id="${esc(hwId)}" data-hw-jump="${esc(hwId)}" data-tip-title="${esc(label)}"${extraAttr}>${esc(label)}</button>`
        : `<strong>${esc(label)}</strong>`;
      return `${btn}${subLine ? `<span class="phb-cell-sub">${esc(subLine)}</span>` : ""}`;
    }

    function selectSotaCategory(category = data.sota_explorer.categories[0]?.id || "caller_id_100k") {
      const gpu = category === "gpu_50m_and_probe";
      state.sotaCategory = category;
      state.sotaMachine = "all";
      state.sotaCase = "all";
      state.sotaMetric = gpu ? "build_mkeys_s" : "batch_ns";
      state.sorts.sota = { key: state.sotaMetric, dir: gpu ? "desc" : "asc" };
    }

    function matchesHardwareSearch(h) {
      const q = state.hwSearch.trim().toLowerCase();
      if (!q) return true;
      const text = `${h.name} ${h.vendor} ${h.family} ${h.architecture} ${h.segment} ${h.cache_spec} ${h.isa_spec} ${h.narrative} ${h.release_year || ""}`;
      return text.toLowerCase().includes(q);
    }

    function focusHardware(id) {
      const target = hwCatalog[id];
      state.tab = "hardware";
      state.focusHw = id;
      // Keep the current selection unless it hides the linked card.
      if (state.hwKind !== target.kind) state.hwKind = "all";
      if (!matchesHardwareSearch(target)) state.hwSearch = "";
    }

    function syncFromHash() {
      const h = (window.location.hash || "").replace(/^#/, "");
      state.focusHw = "";
      if (!h) return;
      const params = new URLSearchParams(h.replace(/^tab-/, "tab="));
      const tab = params.get("tab");
      const t = tab === "use-cases" ? "usecases" : tab;
      if (t && TABS.some((x) => x.id === t)) state.tab = t;
      const cat = data.sota_explorer.categories.find((c) => c.id === params.get("cat"));
      if (t === "sota" || cat) selectSotaCategory(cat?.id);
      const hw = params.get("hw");
      if (hw && hwCatalog[hw]) focusHardware(hw);
    }

    function updateHash() {
      let next = "";
      if (state.tab === "hardware" && state.focusHw) {
        next = `#tab=hardware&hw=${encodeURIComponent(state.focusHw)}`;
      } else if (state.tab === "sota") {
        next = `#tab=sota&cat=${encodeURIComponent(state.sotaCategory)}`;
      } else if (state.tab !== "overview") {
        next = `#tab=${state.tab}`;
      }
      if (window.location.hash !== next) {
        try {
          window.history.replaceState(window.history.state, "", next || window.location.pathname + window.location.search);
        } catch (_) {
          // ignore on file://
        }
      }
    }

    selectSotaCategory();
    syncFromHash();

    // ------------------------------------------------------------------------
    // Tab 1: Overview & Hardware Leaderboard
    // ------------------------------------------------------------------------
    function renderOverview() {
      const families = ["All", "AMD x86-64", "Intel x86-64", "Apple Silicon", "ARM64"];
      const filtered = data.leaderboard.filter(
        (r) => state.archFilter === "All" || r.family === state.archFilter
      );

      const metricDefs = {
        best_ns: { label: "Best 31K Lookup (ns/key, lower is better)", unit: "ns/key", digits: 3, asc: true },
        best_gkeys_s: { label: "Best 31K Throughput (Gkeys/s, higher is better)", unit: "Gkeys/s", digits: 2, asc: false },
        hk_best_gkeys_s: { label: "Peak HashKeys SIMD (Gkeys/s, higher is better)", unit: "Gkeys/s", digits: 2, asc: false },
        pilot_31k_ns: { label: "CompactPilot 31K Lookup (ns/key, lower is better)", unit: "ns/key", digits: 3, asc: true },
      };
      const mDef = metricDefs[state.overviewMetric] || metricDefs.best_ns;
      const chartItems = filtered
        .filter((r) => r[state.overviewMetric] != null)
        .slice()
        .sort((a, b) => (mDef.asc ? a[state.overviewMetric] - b[state.overviewMetric] : b[state.overviewMetric] - a[state.overviewMetric]))
        .map((r) => {
          const hwId = r.hw_id || r.platform_slug;
          const dispName = hwDisplayName(hwCatalog, hwId, r.cpu_model);
          return {
            label: formatBarAxisLabel(hwCatalog, hwId, r.cpu_model, r.os, 35),
            hwId,
            value: Number(r[state.overviewMetric]),
            valueLabel: `${fmtNum(r[state.overviewMetric], mDef.digits)} ${mDef.unit}`,
            color: FAMILY_COLORS[r.family] || SERIES_COLORS[0],
            tipTitle: `${dispName} (${r.os} \u00b7 ${fmtArch(r.arch)})`,
            tipRows: [
              ["Best 31K Lookup", `${fmtNum(r.best_ns, 3)} ns/key (${fmtNum(r.best_gkeys_s, 2)} Gkeys/s)`],
              ["Winning Tier", `${r.best_tier} \u00b7 ${r.best_hash}`],
              ["RawDog JIT Warm", r.jit_warm_us != null ? `${fmtNum(r.jit_warm_us, 1)} \u00b5s (${fmtNum(r.jit_best_ns, 3)} ns)` : "\u2014"],
              ["Peak HashKeys", r.hk_best_gkeys_s != null ? `${fmtNum(r.hk_best_gkeys_s, 2)} Gkeys/s (${r.hk_best_isa})` : "\u2014"],
              ["CompactPilot 31K", r.pilot_31k_ns != null ? `${fmtNum(r.pilot_31k_ns, 3)} ns/key` : "\u2014"],
            ],
          };
        });

      const summaryCols = [
        {
          key: "rank",
          label: "#",
          num: true,
          render: (r) => `<span class="phb-rank-badge ${r.rank <= 3 ? "is-top3" : ""}">${r.rank}</span>`,
        },
        {
          key: "cpu_model",
          label: "CPU / Platform",
          render: (r) => {
            const hwId = r.hw_id || r.platform_slug;
            return hwNameCell(
              hwId,
              hwDisplayName(hwCatalog, hwId, r.cpu_model),
              `${r.os} \u00b7 ${fmtArch(r.arch)}${r.microarchitecture ? " \u00b7 " + r.microarchitecture : ""}`,
              [["Best 31K Lookup", `${fmtNum(r.best_ns, 3)} ns/key (${fmtNum(r.best_gkeys_s, 2)} Gkeys/s)`]]
            );
          },
        },
        {
          key: "release_year",
          label: "Year",
          num: true,
          fmt: (v) => (v == null ? "\u2014" : String(v)),
        },
        {
          key: "msrp_usd",
          label: "MSRP ($)",
          num: true,
          tipTitle: "Approximate Launch MSRP ($USD)",
          tipRows: [["Scope", "1KU tray CPU, GPU MSRP, or base system MSRP for integrated SoCs"]],
          render: (r) =>
            `<span title="${esc(r.msrp_scope || "Approx. launch MSRP")}">${esc(r.msrp_label || fmtUsd(r.msrp_usd))}</span>`,
        },
        {
          key: "best_ns",
          label: "Best (ns)",
          num: true,
          heat: "lower",
          digits: 3,
          tipTitle: "Best 31K Lookup Latency",
          tipRows: [["Metric", "ns/key across all tiers & 6 hashes (lower is faster)"]],
        },
        {
          key: "best_gkeys_s",
          label: "Gk/s",
          num: true,
          heat: "higher",
          digits: 2,
          tipTitle: "Peak 31K Lookup Throughput",
          tipRows: [["Metric", "Billion lookups/sec on a single thread (higher is faster)"]],
        },
        {
          key: "best_tier",
          label: "Winning Hash \u00b7 Tier",
          render: (r) =>
            `<code>${esc(r.best_hash)}</code><span class="phb-cell-sub">${esc(r.best_tier)}${r.winning_compiler ? " \u00b7 " + esc(r.winning_compiler) : ""}</span>`,
        },
        {
          key: "jit_best_ns",
          label: "JIT (ns)",
          num: true,
          heat: "lower",
          digits: 3,
          tipTitle: "Best Online JIT Lookup Latency",
          tipRows: [["Metric", "Fastest RawDog / LLVM online JIT lookup (ns/key, lower is faster)"]],
        },
        {
          key: "jit_warm_us",
          label: "JIT (\u00b5s)",
          num: true,
          heat: "lower",
          digits: 1,
          tipTitle: "Warm Online JIT Compile Latency",
          tipRows: [["Metric", "Microseconds to emit executable machine code (lower is faster)"]],
        },
        {
          key: "hk_best_gkeys_s",
          label: "HK (Gk/s)",
          num: true,
          heat: "higher",
          digits: 2,
          tipTitle: "Peak SIMD HashKeys Throughput",
          tipRows: [["Metric", "Pure GraphHashKeys vertex hashing rate (Gkeys/s, higher is faster)"]],
        },
        {
          key: "pilot_31k_ns",
          label: "Pilot (ns)",
          num: true,
          heat: "lower",
          digits: 3,
          tipTitle: "CompactPilot 31K Lookup Latency",
          tipRows: [["Metric", "~2.68 bits/key minimal perfect hash lookup (ns/key, lower is faster)"]],
        },
      ];

      const hashCols = [
        {
          key: "cpu_model",
          label: "CPU / Platform",
          render: (r) => {
            const hwId = r.hw_id || r.platform_slug;
            return hwNameCell(
              hwId,
              hwDisplayName(hwCatalog, hwId, r.cpu_model),
              `${r.os} \u00b7 ${fmtArch(r.arch)}`
            );
          },
        },
        { key: "release_year", label: "Year", num: true, fmt: (v) => (v == null ? "\u2014" : String(v)) },
        {
          key: "msrp_usd",
          label: "MSRP ($)",
          num: true,
          render: (r) => esc(r.msrp_label || fmtUsd(r.msrp_usd)),
        },
        {
          key: "best_ns",
          label: "Best (ns)",
          num: true,
          heat: "lower",
          digits: 3,
          tipTitle: "Best 31K Lookup Across All 6 Hashes",
          tipRows: [["Unit", "ns/key (lower is faster)"]],
        },
        ...CURATED_HASHES.map((h) => ({
          key: `h_${h.key}`,
          label: `${h.short} (ns)`,
          num: true,
          heat: "lower",
          digits: 3,
          tipTitle: h.key,
          tipRows: [
            ["Role", h.desc],
            ["Unit", "31K lookup latency in ns/key (lower is faster)"],
          ],
          getValue: (r) => (r.hashes_best_ns || {})[h.key],
        })),
      ];

      return `
        <div class="phb-kpi-grid">
          ${data.headline_kpis
            .map(
              (k) => `
            <button type="button" class="phb-kpi-card" data-tone="${esc(k.tone)}" data-jump-tab="${esc(k.tab)}">
              <div class="phb-kpi-label">${esc(k.label)}</div>
              <div class="phb-kpi-value">${esc(k.value)}</div>
              <div class="phb-kpi-sub">${esc(k.sub)}</div>
            </button>`
            )
            .join("")}
        </div>

        <div class="phb-card">
          <div class="phb-card-hdr">
            <div>
              <h3 class="phb-card-title">Cross-Architecture 31K CPU Speed-of-Light Fleet</h3>
              <p class="phb-card-sub">Single-threaded, 100% output-verified 128 KiB L1/L2-resident benchmarks primed from <code>tpn/perfecthash-benchmarks</code> (${data.meta.platform_count} platform/OS profiles, ${data.meta.run_count} longitudinal runs). Hover any bar for full CPU specs, release year, MSRP &amp; engineering notes.</p>
            </div>
            <div class="phb-pill-group">
              ${Object.entries(metricDefs)
                .map(
                  ([k, v]) =>
                    `<button type="button" class="phb-pill ${state.overviewMetric === k ? "is-active" : ""}" data-overview-metric="${esc(k)}">${esc(v.label.split("(")[0].trim())}</button>`
                )
                .join("")}
            </div>
          </div>
          <div class="phb-controls">
            <div class="phb-pill-group">
              ${families
                .map(
                  (f) =>
                    `<button type="button" class="phb-pill ${state.archFilter === f ? "is-active" : ""}" data-arch-filter="${esc(f)}">${esc(f)}</button>`
                )
                .join("")}
            </div>
          </div>
          <div class="phb-legend">
            ${["AMD x86-64", "Intel x86-64", "Apple Silicon", "ARM64"]
              .map(
                (k) =>
                  `<span class="phb-legend-item"><span class="phb-legend-swatch" style="background:${FAMILY_COLORS[k]}"></span>${esc(k)}</span>`
              )
              .join("")}
          </div>
          ${renderHorizontalBarChart(chartItems, {
            xLabel: mDef.label,
            digits: mDef.digits,
            ariaLabel: "CPU Hardware Fleet Comparison",
          })}
        </div>

        <div class="phb-card">
          <div class="phb-card-hdr">
            <div>
              <h3 class="phb-card-title">Hardware Leaderboard (Click Any Column to Sort \u00b7 Hover Any CPU for Full Profile)</h3>
              <p class="phb-card-sub">Emerald = fastest in column; rose = slowest. MSRP shows approx. launch USD (CPU tray or system MSRP for SoCs); click any CPU name to open its full Hardware Catalog card.</p>
            </div>
            <div class="phb-pill-group">
              <button type="button" class="phb-pill ${state.overviewTableView === "summary" ? "is-active" : ""}" data-overview-view="summary">Platform Summary</button>
              <button type="button" class="phb-pill ${state.overviewTableView === "hashes" ? "is-active" : ""}" data-overview-view="hashes">6-Hash Matrix</button>
            </div>
          </div>
          ${
            state.overviewTableView === "summary"
              ? renderSortableTable("leaderboard", filtered, summaryCols, state.sorts)
              : renderSortableTable("leaderboard_hashes", filtered, hashCols, state.sorts)
          }
        </div>
      `;
    }

    // ------------------------------------------------------------------------
    // Tab 2: Scalar & Online JIT Latency
    // ------------------------------------------------------------------------
    function renderScalar() {
      const engineColors = {
        "RawDog JIT": "var(--phb-series-2)",
        "RawDog Scalar": "var(--phb-series-1)",
        "LLVM MCJIT": "var(--phb-series-3)",
        "AOT C++17 (cc)": "var(--phb-series-4)",
        "AOT C11 DSO (cc)": "var(--phb-series-5)",
      };
      const paretoPts = data.scalar_jit.compile_pareto
        .filter((p) => p.compile_us > 0 && p.ns_per_key > 0 && p.ns_per_key < 8)
        .map((p) => {
          const hwId = p.hw_id || resolveSotaHwId(p.cpu_model, hwCatalog);
          const dispName = hwDisplayName(hwCatalog, hwId, p.cpu_model);
          return {
            x: p.compile_us,
            y: p.ns_per_key,
            hwId,
            color: engineColors[p.engine] || SERIES_COLORS[0],
            highlight: p.engine === "RawDog JIT" && p.ns_per_key < 0.55,
            tipTitle: `${dispName} \u00b7 ${p.engine}`,
            tipRows: [
              ["Compile Time", `${fmtNum(p.compile_us, 1)} \u00b5s`],
              ["Lookup Latency", `${fmtNum(p.ns_per_key, 3)} ns/key`],
              ["Hash / ISA", `${p.hash} \u00b7 ${p.isa || "native"}`],
              ["Tier", p.tier],
            ],
          };
        });

      const scaleLabelByKey = {};
      data.scalar_jit.tiers.forEach((t) => {
        const hwId = t.hw_id || t.platform_slug;
        scaleLabelByKey[t.platform_label] = `${hwDisplayName(hwCatalog, hwId, t.cpu_model)} (${t.os})`;
      });
      const scalePlatforms = Array.from(new Set(data.scalar_jit.scale_ladder.map((r) => r.platform_label)));
      if (!scalePlatforms.includes(state.scaleCpu) && scalePlatforms.length) {
        state.scaleCpu = scalePlatforms[0];
      }
      const scaleHwId = (data.scalar_jit.tiers.find((t) => t.platform_label === state.scaleCpu) || {}).hw_id || "";
      const scaleFiltered = data.scalar_jit.scale_ladder.filter((r) => r.platform_label === state.scaleCpu);
      const scaleModes = ["Chm01 AOT Native", "Chm01 RawDog JIT", "CompactPilot"];
      const scaleSeries = scaleModes.map((mode, idx) => ({
        label: mode,
        hwId: scaleHwId,
        color: SERIES_COLORS[idx],
        points: scaleFiltered
          .filter((r) => r.mode === mode)
          .map((r) => ({
            x: r.n_keys,
            y: r.ns_per_key,
            hwId: scaleHwId,
            extraTip: [["Tier", `${r.tier} (${r.hash})`]],
          })),
      }));

      const tierCols = [
        {
          key: "cpu_model",
          label: "CPU / Platform",
          render: (r) => {
            const hwId = r.hw_id || r.platform_slug;
            return hwNameCell(
              hwId,
              hwDisplayName(hwCatalog, hwId, r.cpu_model),
              `${r.os} \u00b7 ${fmtArch(r.arch)}`
            );
          },
        },
        { key: "release_year", label: "Year", num: true, fmt: (v) => (v == null ? "\u2014" : String(v)) },
        { key: "aot_native_scalar_ns", label: "AOT Scalar (ns)", num: true, heat: "lower", digits: 3 },
        { key: "aot_native_batch_ns", label: "AOT Batch (ns)", num: true, heat: "lower", digits: 3 },
        { key: "rawdog_scalar_ns", label: "RawDog x1 (ns)", num: true, heat: "lower", digits: 3 },
        { key: "rawdog_simd_ns", label: "RawDog SIMD (ns)", num: true, heat: "lower", digits: 3 },
        { key: "rawdog_warm_us", label: "RawDog (\u00b5s)", num: true, heat: "lower", digits: 1 },
        { key: "llvm_batch_ns", label: "LLVM JIT (ns)", num: true, heat: "lower", digits: 3 },
        { key: "llvm_warm_us", label: "LLVM (\u00b5s)", num: true, heat: "lower", digits: 0 },
        { key: "c_portable_ns", label: "C Portable (ns)", num: true, heat: "lower", digits: 3 },
        { key: "pilot_31k_ns", label: "Pilot 31K (ns)", num: true, heat: "lower", digits: 3 },
      ];

      const warmVals = data.scalar_jit.tiers
        .map((t) => t.rawdog_warm_us)
        .filter((v) => v != null && v > 0)
        .sort((a, b) => a - b);
      const warmSummaryHtml = warmVals.length
        ? `from <code>${fmtNum(warmVals[0], 1)} \u00b5s</code>, median <code>${fmtNum(warmVals[Math.floor(warmVals.length / 2)], 1)} \u00b5s</code> warm`
        : "microsecond warm";
      const llvmRatios = data.scalar_jit.tiers
        .filter((t) => t.llvm_warm_us > 0 && t.rawdog_warm_us > 0)
        .map((t) => t.llvm_warm_us / t.rawdog_warm_us);
      const llvmRatioHtml = llvmRatios.length
        ? `${Math.round(Math.min(...llvmRatios))}\u00d7\u2013${Math.round(Math.max(...llvmRatios))}\u00d7 faster than LLVM across paired CPUs`
        : "orders of magnitude faster than LLVM";
      const rawdogSimdVals = data.scalar_jit.tiers
        .map((t) => t.rawdog_simd_ns)
        .filter((v) => v != null && v > 0)
        .sort((a, b) => a - b);
      const rawdogMinHtml = rawdogSimdVals.length
        ? `down to <code>${fmtNum(rawdogSimdVals[0], 3)} ns/key</code>`
        : "sub-nanosecond lookup";

      return `
        <div class="phb-section-intro">
          <div>
            <h2>Scalar Lookup Latency &amp; Microsecond Online JIT</h2>
            <p>Comparing ahead-of-time C++17/C11 tables against dependency-free <code>RawDog</code> machine-code emission (${warmSummaryHtml}) and LLVM MCJIT across all ${data.scalar_jit.tiers.length} CPU profiles and key scales from 31K (L1/L2) through 10M (L3/DRAM).</p>
          </div>
        </div>

        <div class="phb-grid-2">
          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">Compile Time vs. Lookup Latency Pareto (Log-X)</h3>
                <p class="phb-card-sub">Bottom-left is optimal. <code>RawDog</code> hits AOT-class lookup speed (${rawdogMinHtml}) while compiling ${llvmRatioHtml} and 4,000\u00d7+ faster than <code>cc</code>.</p>
              </div>
            </div>
            ${renderScatterChart(paretoPts, {
              logX: true,
              xLabel: "Compilation Time (\u00b5s, log scale) \u2014 lower is better",
              yLabel: "Lookup Latency (ns/key)",
              xFmt: (v) => (v >= 1e6 ? `${v / 1e6}s` : v >= 1e3 ? `${v / 1e3}ms` : `${v}\u00b5s`),
              yDigits: 2,
              legend: Object.entries(engineColors).map(([label, color]) => ({ label, color })),
            })}
          </div>

          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">Cache-Tier Scale Ladder (31K \u2192 10M Keys)</h3>
                <p class="phb-card-sub">Watch <code>Chm01</code> (~33\u201367 bpk) vs. <code>CompactPilot</code> (~2.68 bpk) as tables grow across L1d, L2, L3, and DRAM.</p>
              </div>
              <select class="phb-select" data-scale-cpu aria-label="Select CPU platform">
                ${scalePlatforms
                  .map((p) => `<option value="${esc(p)}" ${p === state.scaleCpu ? "selected" : ""}>${esc(scaleLabelByKey[p] || p)}</option>`)
                  .join("")}
              </select>
            </div>
            ${renderLineChart(scaleSeries, {
              xCategories: [31016, 100000, 1000000, 10000000],
              xFmt: fmtKeys,
              xLabel: "Table Cardinality (N keys)",
              yLabel: "Lookup Latency (ns/key)",
              xTipLabel: "Keys (N)",
              yTipLabel: "Latency",
              unit: "ns/key",
              yDigits: 2,
            })}
          </div>
        </div>

        <div class="phb-card">
          <div class="phb-card-hdr">
            <div>
              <h3 class="phb-card-title">Execution Tier Breakdown Across Platforms (31,016 Keys \u00b7 ns/key &amp; JIT \u00b5s)</h3>
              <p class="phb-card-sub">Hover any CPU name for full microarchitecture specs &amp; engineering narrative.</p>
            </div>
          </div>
          ${renderSortableTable("tiers", data.scalar_jit.tiers, tierCols, state.sorts)}
        </div>
      `;
    }

    // ------------------------------------------------------------------------
    // Tab 3: Vector / SIMD & HashKeys
    // ------------------------------------------------------------------------
    function renderSimd() {
      const hkOsCounts = {};
      data.simd_vector.hashkeys.forEach((r) => {
        hkOsCounts[r.hw_id] = (hkOsCounts[r.hw_id] || 0) + 1;
      });
      const hkItems = data.simd_vector.hashkeys.map((r) => {
        const dispName = hwDisplayName(hwCatalog, r.hw_id, r.cpu_model);
        const suffix =
          (hkOsCounts[r.hw_id] || 0) > 1
            ? `${shortOs(r.os)} \u00b7 ${r.best_isa}`
            : r.best_isa;
        return {
          label: formatBarAxisLabel(hwCatalog, r.hw_id, r.cpu_model, suffix, 35),
          hwId: r.hw_id,
          value: r.best_gkeys_s,
          valueLabel: `${fmtNum(r.best_gkeys_s, 2)} Gk/s`,
          color: FAMILY_COLORS[r.family] || SERIES_COLORS[1],
          tipTitle: `${dispName} (${r.os} \u00b7 ${r.best_isa})`,
          tipRows: [
            ["Peak HashKeys", `${fmtNum(r.best_gkeys_s, 2)} Gkeys/s (${fmtNum(r.best_ns, 4)} ns/key)`],
            ["Winning Hash", r.best_hash],
            ["Scalar Baseline", r.scalar_ns != null ? `${fmtNum(r.scalar_ns, 4)} ns/key` : "\u2014"],
            ["SIMD Speedup", r.simd_speedup_x != null ? `${fmtNum(r.simd_speedup_x, 2)}x vs scalar` : "\u2014"],
          ],
        };
      });

      const widthTop = data.simd_vector.width_scaling.slice(0, 8).map((r) => {
        const dispName = hwDisplayName(hwCatalog, r.hw_id, r.cpu_model);
        return {
          label: hwShortName(hwCatalog, r.hw_id, r.cpu_model),
          fullLabel: `${dispName} (${r.os} \u00b7 ${fmtArch(r.arch)})`,
          hwId: r.hw_id,
          subLabel: `${shortOs(r.os)} \u00b7 ${fmtArch(r.arch, true)}`,
          values: {
            x1: r.rawdog_x1_ns,
            x4: r.rawdog_x4_ns,
            x8: r.rawdog_x8_ns,
            x16: r.rawdog_x16_ns,
          },
          extraTip: [
            ["AOT Native Scalar", r.aot_scalar_ns != null ? `${fmtNum(r.aot_scalar_ns, 3)} ns/key` : "\u2014"],
          ],
        };
      });

      const hkCols = [
        {
          key: "cpu_model",
          label: "CPU / Platform",
          render: (r) =>
            hwNameCell(
              r.hw_id,
              hwDisplayName(hwCatalog, r.hw_id, r.cpu_model),
              `${r.os} \u00b7 ${r.best_isa}`
            ),
        },
        { key: "release_year", label: "Year", num: true, fmt: (v) => (v == null ? "\u2014" : String(v)) },
        { key: "best_gkeys_s", label: "Peak (Gk/s)", num: true, heat: "higher", digits: 2 },
        { key: "best_ns", label: "Best (ns)", num: true, heat: "lower", digits: 4 },
        { key: "scalar_ns", label: "Scalar (ns)", num: true, heat: "lower", digits: 4 },
        { key: "simd_speedup_x", label: "SIMD Gain", num: true, heat: "higher", fmt: (v) => `${fmtNum(v, 2)}x` },
        ...CURATED_HASHES.map((h) => ({
          key: `hk_${h.key}`,
          label: `${h.short} (ns)`,
          num: true,
          heat: "lower",
          digits: 4,
          tipTitle: `${h.key} (HashKeys SIMD)`,
          tipRows: [
            ["Role", h.desc],
            ["Unit", "Pure vertex hashing latency in ns/key (lower is faster)"],
          ],
          getValue: (r) => (r.per_hash_best_isa_ns || {})[h.key],
        })),
      ];

      const widthCols = [
        {
          key: "cpu_model",
          label: "CPU / Platform",
          render: (r) =>
            hwNameCell(
              r.hw_id,
              hwDisplayName(hwCatalog, r.hw_id, r.cpu_model),
              `${r.os} \u00b7 ${fmtArch(r.arch)}`
            ),
        },
        { key: "release_year", label: "Year", num: true, fmt: (v) => (v == null ? "\u2014" : String(v)) },
        { key: "aot_scalar_ns", label: "AOT Scalar (ns)", num: true, heat: "lower", digits: 3 },
        { key: "rawdog_x1_ns", label: "RawDog x1 (ns)", num: true, heat: "lower", digits: 3 },
        {
          key: "rawdog_x4_ns",
          label: "RawDog x4 (ns)",
          num: true,
          heat: "lower",
          digits: 3,
          tipTitle: "RawDog SIMD 4-Lane Batch",
          tipRows: [["ISA", "128-bit NEON (ARM64) or 128-bit AVX (x86-64)"]],
        },
        {
          key: "rawdog_x8_ns",
          label: "RawDog x8 (ns)",
          num: true,
          heat: "lower",
          digits: 3,
          tipTitle: "RawDog SIMD 8-Lane Batch",
          tipRows: [["ISA", "256-bit AVX2 (x86-64) or unrolled 2\u00d7128-bit NEON (ARM64)"]],
        },
        {
          key: "rawdog_x16_ns",
          label: "RawDog x16 (ns)",
          num: true,
          heat: "lower",
          digits: 3,
          tipTitle: "RawDog SIMD 16-Lane Batch",
          tipRows: [["ISA", "512-bit AVX-512 / 2\u00d7AVX2 (x86-64) or 4\u00d7128-bit NEON (ARM64)"]],
        },
      ];

      return `
        <div class="phb-section-intro">
          <div>
            <h2>Vector / SIMD Lookup Scaling &amp; Pure <code>HashKeys</code> ALU Speed-of-Light</h2>
            <p>Separating pure SIMD multiply-shift vertex generation (<code>GraphHashKeys</code> peaking at <strong>24.18 Gkeys/s / 0.041 ns/key</strong> on Zen 5 AVX-512) from gather-limited end-to-end <code>RawDog_SIMD</code> table lookups across <code>x1</code>, <code>x4</code>, <code>x8</code>, and <code>x16</code> widths.</p>
          </div>
        </div>

        <div class="phb-grid-2">
          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">Peak Vector <code>HashKeys</code> Throughput (Gkeys/s)</h3>
                <p class="phb-card-sub">Pure SIMD hashing pipeline without table gathers (higher is better). Hover any CPU label or bar for hardware profile.</p>
              </div>
            </div>
            ${renderHorizontalBarChart(hkItems, {
              width: 860,
              xLabel: "Throughput (Gkeys/s, higher is better)",
              digits: 1,
              rowH: 22,
              padL: 245,
            })}
          </div>

          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title"><code>RawDog_SIMD</code> Lookup Latency by Vector Width (Top 8 CPUs)</h3>
                <p class="phb-card-sub">End-to-end table lookup (<code>ns/key</code>, lower is better). Hover any x-axis CPU label or bar for specs &amp; click to open its Hardware card.</p>
              </div>
            </div>
            ${renderGroupedBarChart(
              widthTop,
              [
                { key: "x1", label: "RawDog x1 (Scalar)", color: SERIES_COLORS[6] },
                { key: "x4", label: "RawDog x4 (128-bit/NEON)", color: SERIES_COLORS[2] },
                { key: "x8", label: "RawDog x8 (AVX2/2\u00d7NEON)", color: SERIES_COLORS[1] },
                { key: "x16", label: "RawDog x16 (AVX-512/4\u00d7NEON)", color: SERIES_COLORS[0] },
              ],
              { width: 900, yLabel: "Latency (ns/key, lower is better)", unit: "ns/key", digits: 3, height: 340 }
            )}
          </div>
        </div>

        <div class="phb-card">
          <div class="phb-card-hdr">
            <div>
              <h3 class="phb-card-title">Pure <code>HashKeys</code> Matrix by Hash Function (ns/key)</h3>
              <p class="phb-card-sub">Per-hash SIMD vertex generation latency on each platform's fastest ISA.</p>
            </div>
          </div>
          ${renderSortableTable("hashkeys", data.simd_vector.hashkeys, hkCols, state.sorts)}
        </div>

        <div class="phb-card">
          <div class="phb-card-hdr">
            <div>
              <h3 class="phb-card-title">Full ${data.simd_vector.width_scaling.length}-Platform SIMD Lookup Width Table (ns/key)</h3>
              <p class="phb-card-sub">Comparing AOT Native scalar against RawDog emitted scalar, x4, x8, and x16 vector paths.</p>
            </div>
          </div>
          ${renderSortableTable("simd_widths", data.simd_vector.width_scaling, widthCols, state.sorts)}
        </div>
      `;
    }

    // ------------------------------------------------------------------------
    // Tab 4: Solving & Construction
    // ------------------------------------------------------------------------
    // Measurement boundaries are selected before units or ranking. A missing
    // run stays empty, even when another harness timed the same solver.
    const fleet = data.gpu.fleet;
    const sizes = [1000000, 10000000, 50000000];
    const bySize = (rows, keys) => rows.find((r) => r.n_keys === keys) || {};
    const algebra = (g, keys, family) =>
      g.algebraic_opph.find((r) => r.n_keys === keys && r.family === family) || {};

    function choices(field, label, options) {
      return `<div class="phb-pill-group" role="group" aria-label="${esc(label)}">${options.map(([value, text]) => {
        const active = state[field] === value;
        return `<button type="button" class="phb-pill${active ? " is-active" : ""}" aria-pressed="${active}" data-fleet="${field}" data-value="${esc(value)}">${esc(text)}</button>`;
      }).join("")}</div>`;
    }

    function selectField(attr, label, current, options) {
      return `<label class="phb-select-label">${esc(label)}
        <select class="phb-select" ${attr}>${options.map(([value, text]) =>
          `<option value="${esc(value)}"${current === value ? " selected" : ""}>${esc(text)}</option>`
        ).join("")}</select></label>`;
    }

    function fleetSelect(field, label, options) {
      return selectField(`data-fleet="${field}"`, label, state[field], options);
    }

    function sizeChoices(field, values = sizes) {
      return choices(field, "Key count", values.map((n) => [n, fmtKeys(n)]));
    }

    function rankChart(rows, key, title, unit, lower, digits) {
      const narrow = window.innerWidth <= 560;
      const ranked = rows.filter((r) => r[key] != null)
        .sort((a, b) => lower ? a[key] - b[key] : b[key] - a[key]);
      return renderHorizontalBarChart(ranked.map((r, i) => ({
        label: r.gpu,
        hwId: r.hw_id,
        value: r[key],
        valueLabel: fmtNum(r[key], digits),
        color: SERIES_COLORS[i === 0 ? 1 : 0],
        tipTitle: r.gpu,
        tipRows: [[title, `${fmtNum(r[key], digits)} ${unit}`], ["Environment", r.environment]],
      })), {
        width: narrow ? 365 : 610, padL: 134, padR: 60, rowH: narrow ? 24 : 29,
        digits: Math.min(2, digits), ticks: narrow ? 3 : 5,
        ariaLabel: title, xLabel: `${title} (${unit}, ${lower ? "lower" : "higher"} is faster)`,
      });
    }

    // Each column has its own zero-based scale. Ratios additionally show
    // parity, so a slowdown remains visible even in the fastest row.
    function fleetGrid(id, rows, metrics) {
      const columns = [{
        key: "gpu", label: "GPU",
        render: (r) => hwNameCell(r.hw_id, r.gpu, r.detail),
      }];
      for (const [key, label, unit, digits = 2] of metrics) {
        const values = rows.map((r) => r[key]).filter((v) => v != null);
        if (!values.length) continue;
        const ratio = unit === "×";
        const max = Math.max(...values, ratio ? 1 : 0);
        columns.push({
          key, label: `${label} ${unit}`, num: true,
          defaultDir: unit === "ms" || unit === "µs" ? "asc" : "desc",
          render: (r) => {
            const v = r[key];
            if (v == null) return "—";
            const color = ratio ? (v < 1 ? "var(--phb-warn)" : "var(--phb-win)") : SERIES_COLORS[0];
            const fill = (v / max * 100).toFixed(2);
            return `<span class="phb-reading">${fmtNum(v, digits)}
              <svg viewBox="0 0 100 5" preserveAspectRatio="none" aria-hidden="true">
                <rect width="${fill}" height="5" rx="1" fill="${color}"/>
                ${ratio ? `<path d="M${100 / max} 0v5" stroke="currentColor" vector-effect="non-scaling-stroke"/>` : ""}
              </svg></span>`;
          },
        });
      }
      return renderSortableTable(id, rows, columns, state.sorts);
    }

    function measurement(g, detail = "") {
      return { gpu: g.label, hw_id: g.profile_id, environment: g.environment, detail };
    }

    const shardNote = `<p class="phb-reading-note"><strong>Why the rate rises.</strong>
      At 1M keys four shards share a roughly 1.5–2.2 ms sort/scan floor. At 10M, 39 shards
      give 84–188 SM GPUs more independent work and spread that CUB cost across ten times
      as many keys. On B200 and datacenter GB300, 1M still finishes in about 2.4–2.5 ms, roughly
      four times sooner. H100 takes 2.62 ms at 1M versus 13.83 ms at 10M. On GB10, N1X and RTX A2000 Laptop (20–48 SMs), the smaller
      working set fits more readily in L2 and 1M beats 10M in Mkeys/s. N1X recovers at 50M.
      These are measured curves. Cache pressure and parallelism are possible explanations.</p>`;

    function hostPath(g) {
      if (g.skips["link64.host_numa_ms"]) return "Registered staging";
      if (g.environment.includes("WSL2")) return "WSL2";
      if (g.hw_id === "nvidia-gb10") return "Coherent host";
      if (g.device_props.coherent_host) return "NVLink-C2C";
      if (["nvidia-jetson-orin", "nvidia-n1x-gpu"].includes(g.hw_id)) return "Integrated";
      return "PCIe";
    }

    function constructionPanel() {
      const keys = state.buildKeys;
      const host = state.buildPath === "host";
      const time = state.buildUnit === "ms";
      const series = [
        ["peel", "Chm02 peel"], ["wuf", "Link64 WUF"], ["link", "Link64 .GPU"],
        ["bank", "Bank-A"], ["Rot31", "Rot31"], ["TwoEq64", "TwoEq64"],
        ["TwoEq64-1.25", "TwoEq64-1.25"], ["CompactPilot", "CompactPilot"],
      ];
      const rows = fleet.map((g) => {
        const link = bySize(g.link64, keys);
        const bank = bySize(g.contraction, keys);
        const row = measurement(g, host && keys !== 50000000 ? hostPath(g) : "");
        for (const [key] of series) {
          let ms;
          if (key === "peel") ms = !host && link.create_peel_solver_ms;
          else if (key === "wuf") ms = !host && link.create_link64_solver_ms;
          else if (key === "link") ms = host ? link.host_numa_ms : link.device_ms;
          else if (key === "bank") ms = !host && bank.bank_a_contract_ms;
          else {
            const sample = algebra(g, keys, key);
            ms = host ? sample.build_host_ms : sample.build_dev_ms;
          }
          row[key] = ms > 0 ? (time ? ms : keys / (ms * 1000)) : null;
        }
        return row;
      });
      const available = series.filter(([key]) => rows.some((r) => r[key] != null));
      const [key, title] = available.find(([k]) => k === state.buildSolver) || available[0];
      const unit = time ? "ms" : "Mkeys/s";
      return `<div class="phb-card">
        <h3 class="phb-card-title">Construction across ${data.meta.gpu_count} GPU models</h3>
        <p class="phb-card-sub">Choose a solver to rank devices. Sort the columns below to compare methods within a timing boundary.</p>
        <div class="phb-controls phb-fleet-controls">
          ${sizeChoices("buildKeys", [1000000, 10000000, 25000000, 50000000])}
          ${choices("buildUnit", "Construction metric", [["ms", "Time (ms)"], ["rate", "Throughput (Mkeys/s)"]])}
          ${choices("buildPath", "Data movement", [["device", "Device-resident"], ["host", "Host → GPU → host"]])}
          ${selectField('data-fleet="buildSolver"', "Rank by", key, available)}
        </div>
        <div class="phb-build-comparison">
          ${rankChart(rows, key, title, unit, time, time ? 3 : 1)}
          <div>
            <h4>What the clock covers</h4>
            <p>${host ? "Link64 includes host transfers. RTX 5070 and N1X use registered staging because node placement was unavailable. Algebraic builds use the host input and return path. The paired CLI and contraction tests have no host round trip." :
              "Chm02 peel and Link64 WUF are paired PerfectHashCreate solver times at 1M and 10M. Link64 .GPU times a standalone solve. Bank-A times multi-draw contraction. Rates here express input keys per elapsed time."}</p>
            <p>Rot31 and TwoEq64 preserve caller IDs. CompactPilot chooses slots. These are 32-bit inputs. The GPU tab measures a separate 64-bit Pilot build. Link64 and contraction stop at 25M, the other builders go from 10M to 50M.</p>
            <h4>Where peeling catches up</h4>
            <p>Link64 links roots with a packed parent and potential in one atomic update, avoiding repeated leaf passes. At 10M that saves time on RTX 5080 (1.52×), H100 (1.68×) and datacenter Blackwell (2.83–2.89×). Irregular parent walks and atomic retries can outweigh the savings. Jetson Orin reaches 0.91×, RTX A6000 0.99× and A2000 Laptop about 1×.</p>
          </div>
        </div>
        ${fleetGrid("construction", rows, available.map(([k, name]) => [k, name, unit, time ? 3 : 1]))}
      </div>`;
    }

    function accelerationPanel() {
      const rows = fleet.map((g) => ({
        ...measurement(g),
        one: bySize(g.link64, 1000000).speedup_vs_peel_x,
        ten: bySize(g.link64, 10000000).speedup_vs_peel_x,
        bank10: bySize(g.contraction, 10000000).speedup_x,
        bank25: bySize(g.contraction, 25000000).speedup_x,
        refill: g.runtime_lookups.shortlist_2048_speedup_x,
        replay: g.runtime_lookups_main_replay?.shortlist_2048_speedup_x,
      }));
      const ratios = rows.map((r) => r.refill).filter((v) => v != null);
      return `<div class="phb-card">
        <h3 class="phb-card-title">Solver acceleration · baseline time ÷ candidate time</h3>
        <p class="phb-card-sub">Link64 versus peeling, Bank-A versus direct weighted union-find, ranked shortlist refill versus ordered search at 2,048 attempts. Each column scales independently. The tick marks parity. Amber bars mark slowdowns and — means unmeasured.</p>
        ${fleetGrid("acceleration", rows, [
          ["one", "Link64 1M", "×"], ["ten", "Link64 10M", "×"],
          ["bank10", "Bank-A 10M", "×"], ["bank25", "Bank-A 25M", "×"],
          ["refill", "Ranked", "×"], ["replay", "Replay", "×"],
        ])}
        <p class="phb-reading-note">${ratios.length ? `Ranked refill ranges from ${fmtNum(Math.min(...ratios))}× to ${fmtNum(Math.max(...ratios))}×.` : "No ranked measurements."}
          The earlier series spans about 12–26×. N1X, RTX PRO 6000 and workstation GB300 use the newer path.
          Replay shows that path on the five datacenter GPUs. Compare revisions separately.
          Bank-A reuses the first endpoint across retries. Setup can outweigh the savings. On workstation GB300, contraction took 163.12 ms at 10M versus 3.47 ms for direct WUF. A separate repeat traced most of the time to preparation.
          In a separate fixed-multiplier search, <code>FixedSeed1Contraction</code> processed
          <strong>24.9M graphs/s</strong> on 4× B200 for <code>msedge-283263</code>.</p>
      </div>`;
    }

    function localityPanel() {
      const keys = state.localityKeys;
      const rows = fleet.map((g) => {
        const link = bySize(g.link64, keys);
        const placement = link.partition_vmm_placement;
        const path = hostPath(g);
        return {
          ...measurement(g, placement ? `${path} · ${placement} VMM` : path),
          local: link.host_numa_ms, staged: link.host_staged_ms, zero: link.host_zerocopy_ms,
          pair: link.pair_ms, split: link.partition_ms, vmm: link.partition_vmm_ms,
        };
      });
      return `<div class="phb-card">
        <h3 class="phb-card-title">Host locality and dual-die Link64 scaling</h3>
        <div class="phb-controls phb-fleet-controls">${sizeChoices("localityKeys", [4000, 31000, 100000, 1000000, 10000000, 25000000])}</div>
        ${fleetGrid("locality", rows, [
          ["local", "Host", "ms", 4], ["staged", "Staged", "ms", 4], ["zero", "Zerocopy", "ms", 4],
          ["pair", "Pair", "ms", 4], ["split", "Partition", "ms", 4], ["vmm", "Partition-VMM", "ms", 4],
        ])}
        <p class="phb-reading-note">Host uses NUMA placement where available, with registered staging on RTX 5070 and N1X. Zerocopy uses managed memory on systems without in-place host access. At 10M, the host round trip takes 1.30 ms on GB200 over NVLink-C2C and 3.03 ms on B200 over PCIe. Coherent workers can use local pages directly through 16,384 keys. Zerocopy wins on GB200 at 4K and trails NUMA at 31K.
          The last three columns time two solves. Pair runs them in sequence. Partition splits SMs by count. Only B200 used native locality domains for partition-VMM. GB200 and both Ultra models used device-wide pages. Neither WSL2 guest reported in-place host access.</p>
      </div>`;
    }

    function lookupPanel() {
      const rate = "Gprobes/s";
      const families = {
        pilot: ["CompactPilot · 2.67 bpk", [
          ["pilot_aligned32_gprobes_s", "Aligned 32", rate],
          ["pilot_aligned64_gprobes_s", "Aligned 64", rate],
          ["pilot_streaming64_gprobes_s", "StreamingPilot64", rate],
          ["resident", "Resident u64", rate],
        ]],
        chm: ["Chm02", [
          ["chm02_sym_gprobes_s", "Symmetric", rate],
          ["chm02_asym_gprobes_s", "Asymmetric", rate],
        ]],
        opph: ["Algebraic · u32", [
          ["CompactPilot", "Pilot · 2.67", rate],
          ["CompactPilot+Row", "Pilot+Row · 34.67", rate],
          ["Rot31", "Rot31 · 67.2", rate],
          ["TwoEq64", "TwoEq64 · 44.8", rate],
          ["TwoEq64-1.25", "TwoEq64-1.25 · 40", rate],
        ]],
        ptx: ["RawDog PTX", [
          ["rawdog_ptx_sym_gprobes_s", "Symmetric", rate],
          ["rawdog_ptx_asym_gprobes_s", "Asymmetric", rate],
          ["rawdog_ptx_emit_us", "Emit", "µs", 3],
          ["rawdog_ptx_load_ms", "Load", "ms", 3],
        ]],
        join: ["Fused star join · 100% hits", [
          ["star_join_100_direct_x", "Direct", "×"],
          ["star_join_100_staged_x", "Staged", "×"],
          ["star_join_100_direct_us", "Direct", "µs"],
          ["star_join_100_staged_us", "Staged", "µs"],
        ]],
        gf2: ["GF(2) retrieval", [
          ["gf2_8bit_gprobes_s", "8-bit", rate], ["gf2_16bit_gprobes_s", "16-bit", rate],
          ["gf2_8bit_build_us", "8-bit build", "µs"], ["gf2_16bit_build_us", "16-bit build", "µs"],
        ]],
      };
      const [name, metrics] = families[state.lookupFamily];
      const [key, title, unit, digits = 2] = metrics.find(([k]) => k === state.lookupMetric) || metrics[0];
      const rows = fleet.map((g) => {
        const revision = g.runtime_lookups_commit || g.commit;
        const detail = state.lookupFamily === "opph" ? g.commit : revision;
        const row = {
          ...measurement(g, detail.slice(0, 8)), ...g.runtime_lookups,
          resident: bySize(g.pilot_mphf, state.lookupKeys).probe_gprobes_s,
        };
        if (state.lookupFamily === "opph") {
          for (const [family] of metrics) row[family] = algebra(g, state.lookupKeys, family).probe_gprobes_s;
        }
        return row;
      });
      const notes = {
        pilot: "Key count changes the resident u64 series only. The aligned and StreamingPilot64 kernels have fixed inputs and 16,777,216 probes. Streaming uses the actual streaming dispatch.",
        chm: "Symmetric and asymmetric index probes use resident member keys. Neither path checks membership.",
        opph: "Labels give bits per key. CompactPilot returns a slot. Adding the row array restores caller IDs, as do the algebraic families. Rates use the normal cache policy.",
        ptx: "Emission and driver load apply to the symmetric kernel. Probe timing excludes both setup steps.",
        join: "All 4,194,304 facts match. Each speedup is the median of ten paired materializing pipeline times divided by the corresponding single-pass time. Direct and staged have separate controls.",
        gf2: "Retrieval stores 8-bit or 16-bit values for 262,144 members. Build time is separate from the member probe rate.",
      };
      return `<div class="phb-card">
        <h3 class="phb-card-title">Runtime lookup leaderboard</h3>
        <div class="phb-controls phb-fleet-controls">
          ${fleetSelect("lookupFamily", "Family", Object.entries(families).map(([k, [label]]) => [k, label]))}
          ${selectField('data-fleet="lookupMetric"', "Rank by", key, metrics.map(([k, label, u]) => [k, `${label} (${u})`]))}
          ${["opph", "pilot"].includes(state.lookupFamily) ? sizeChoices("lookupKeys") : ""}
        </div>
        <div class="phb-build-comparison">
          ${rankChart(rows, key, title, unit, unit === "ms" || unit === "µs", digits)}
          <div>
            <h4>${esc(name)}</h4><p>${notes[state.lookupFamily]}</p>
            <p>The revision under each device identifies its runtime sample. The resident Pilot and algebraic sweeps use ${esc(fleet[0].commit.slice(0, 8))}.
            The earlier H100 runtime sample reported 60 MiB L2, the new HBM3 run 50 MiB. Workstation and datacenter GB300 are different systems.</p>
            ${fleetGrid("runtime", rows, metrics)}
          </div>
        </div>
      </div>`;
    }

    function cachePanel() {
      const cache = fleet.flatMap((g) => g.pilot_persist_keys
        .filter((r) => r.n_keys === 100000000)
        .map((r) => ({
          ...measurement(g, r.l2_fraction == null ? "No set-aside" : `${r.l2_fraction}× L2 policy`),
          normal: r.normal_gprobes_s, hint: r.persist_gprobes_s, speed: r.speedup_x,
        })));
      const hot = fleet.map((g) => {
        const r = bySize(g.hot_key_pinning, state.hotKeys);
        return { ...measurement(g), base: r.baseline_gprobes_s, pin: r.monotone_pinned_gprobes_s, speed: r.speedup_x };
      }).filter((r) => r.pin != null);
      const cliff = fleet.map((g) => {
        const r = algebra(g, 10000000, "Rot31").l2_sweep;
        if (!r) return null;
        return { ...measurement(g), normal: r.normal_gprobes_s, half: r.half_gprobes_s, full: r.full_gprobes_s };
      }).filter(Boolean);
      return `<div class="phb-grid-2">
        <div class="phb-card">
          <h3 class="phb-card-title">CompactPilot · 100M keys</h3>
          <p class="phb-card-sub">Normal versus <code>persist_keys</code> resident probes. A persisting L2 window is a hint. The V100 has no reservation capacity.</p>
          ${fleetGrid("persist", cache, [
            ["normal", "Normal", "Gp/s"], ["hint", "Persist", "Gp/s"], ["speed", "Gain", "×"],
          ])}
          <p class="phb-reading-note">The five datacenter gains span about +14% to +35%. The RTX 5080 gains 28%. Small caches can lose throughput, including GB10 and N1X. Ratios come from paired trials.</p>
        </div>
        <div class="phb-card">
          <h3 class="phb-card-title">Monotone Bank-1 · 1% hot keys</h3>
          <div class="phb-controls phb-fleet-controls">${sizeChoices("hotKeys", [1000000, 10000000])}</div>
          <p class="phb-card-sub">The first attempt combines a monotone Bank-1 multiplier with hot-key pinning in eligible trees. The gain measures both changes together.</p>
          ${fleetGrid("hot", hot, [
            ["base", "Baseline", "Gp/s"], ["pin", "Pinned", "Gp/s"], ["speed", "Gain", "×"],
          ])}
          <p class="phb-reading-note">At 1M, the datacenter gains run from +21% to +45%. They shrink to single digits at 10M. RTX PRO 6000 is near parity at 1M. A best-of-1,024 search can select a later draw and lose the first-draw locality benefit entirely. This sweep measures the first attempt.</p>
        </div>
      </div>
      <div class="phb-card">
        <h3 class="phb-card-title">Where a larger L2 window hurts</h3>
        <p class="phb-card-sub">With 10M Rot31 keys, the half-L2 window costs 21–23% versus normal on dual-reticle B200, GB200, B300 and GB300. Expanding the window further has a smaller effect. Single-die RTX PRO 6000 stays near 71–72 Gprobes/s across all three policies. For 100M CompactPilot keys the smaller pilot array fits in both workstation windows. The 28% gain on single-die RTX 5080 applies to that separate workload.</p>
        ${fleetGrid("cliff", cliff, [
          ["normal", "Normal", "Gp/s"], ["half", "0.5× L2", "Gp/s"], ["full", "1.0× L2", "Gp/s"],
        ])}
      </div>`;
    }

    function renderSolving() {
      const cpRows = data.solving.compact_pilot_cpu_scaling.filter(
        (r) => r.keys === state.solvingKeys
      );
      const cpus = Array.from(new Set(cpRows.map((r) => r.cpu)));
      const cpSeries = cpus.map((cpu, idx) => {
        const cpuHwId = resolveSotaHwId(cpu, hwCatalog);
        return {
          label: cpu,
          hwId: cpuHwId,
          color: SERIES_COLORS[idx % SERIES_COLORS.length],
          points: cpRows
            .filter((r) => r.cpu === cpu)
            .map((r) => ({
              x: r.threads,
              y: state.solvingMetric === "mkeys_per_s" ? r.mkeys_per_s : r.speedup_vs_1t_x,
              hwId: cpuHwId,
              extraTip: [
                ["Solve Time", `${fmtNum(r.solve_ms, 1)} ms`],
                ["Shards", String(r.shards)],
                ["Speedup vs 1T", `${fmtNum(r.speedup_vs_1t_x, 2)}x`],
              ],
            })),
        };
      });

      const b300 = data.solving.b300_multigpu_chm02 || [];
      const b300Series = [
        {
          label: "Warm Search (s)",
          hwId: "nvidia-b300",
          color: SERIES_COLORS[1],
          points: b300.map((r) => ({
            x: r.gpus,
            y: r.warm_search_s,
            hwId: "nvidia-b300",
            extraTip: [["Warm Speedup", `${fmtNum(r.warm_speedup_x, 2)}x`]],
          })),
        },
        {
          label: "Warm Creation (s)",
          hwId: "nvidia-b300",
          color: SERIES_COLORS[0],
          points: b300.map((r) => ({ x: r.gpus, y: r.warm_creation_s, hwId: "nvidia-b300" })),
        },
        {
          label: "Cold Wall Time (s, includes host init)",
          hwId: "nvidia-b300",
          color: SERIES_COLORS[4],
          dashed: true,
          points: b300.map((r) => ({ x: r.gpus, y: r.cold_wall_s, hwId: "nvidia-b300" })),
        },
      ];

      const giRows = data.solving.graph_impl_comparison || [];
      const giGroups = [];
      const giKeys = Array.from(new Set(giRows.map((r) => `${r.n_keys}|${r.threads}`)));
      giKeys.forEach((k) => {
        const [nStr, tStr] = k.split("|");
        const g2 = giRows.find((r) => r.n_keys === Number(nStr) && r.threads === Number(tStr) && r.graph_impl === 2);
        const g3 = giRows.find((r) => r.n_keys === Number(nStr) && r.threads === Number(tStr) && r.graph_impl === 3);
        if (g2 && g3) {
          giGroups.push({
            label: `${fmtKeys(Number(nStr))} (${tStr}T)`,
            fullLabel: `${Number(nStr).toLocaleString()} keys \u00b7 ${tStr} thread(s)`,
            values: { g2: g2.solve_ms, g3: g3.solve_ms },
            extraTip: [
              ["GraphImpl2 L1d Misses", `${fmtNum(g2.l1d_misses_m, 2)}M`],
              ["GraphImpl3 L1d Misses", `${fmtNum(g3.l1d_misses_m, 2)}M`],
              ["Speedup", `${fmtNum(g2.solve_ms / g3.solve_ms, 2)}x`],
            ],
          });
        }
      });

      const seeds = (data.solving.seed_determinism || {}).rows || [];
      const seedTimes = seeds.map((s) => s.build_ms).filter((v) => v != null);
      const seedMin = seedTimes.length ? Math.min(...seedTimes) : 0;
      const seedMax = seedTimes.length ? Math.max(...seedTimes) : 0;

      return `
        <div class="phb-section-intro">
          <div>
            <h2>Solving and construction</h2>
            <p>Compare GPU builders, then explore CPU thread counts, graph implementations, repeatability and multi-GPU search.</p>
          </div>
          <a class="phb-pill-badge" href="${esc(data.meta.benchmarks_repo_url)}" target="_blank" rel="noopener">perfecthash-benchmarks \u2197</a>
        </div>

        ${constructionPanel()}
        ${accelerationPanel()}
        ${localityPanel()}

        <div class="phb-card">
          <div class="phb-card-hdr">
            <div>
              <h3 class="phb-card-title"><code>CompactPilot</code> Multi-Core CPU Construction Scaling</h3>
              <p class="phb-card-sub">Sharded parallel pilot search across 1M, 10M, and 50M 64-bit keys on ${cpus.length} CPU configurations.</p>
            </div>
            <div class="phb-controls" style="margin-bottom:0">
              <div class="phb-pill-group">
                ${[1000000, 10000000, 50000000]
                  .map(
                    (n) =>
                      `<button type="button" class="phb-pill ${state.solvingKeys === n ? "is-active" : ""}" data-solving-keys="${n}">${fmtKeys(n)} Keys</button>`
                  )
                  .join("")}
              </div>
              <div class="phb-pill-group">
                <button type="button" class="phb-pill ${state.solvingMetric === "mkeys_per_s" ? "is-active" : ""}" data-solving-metric="mkeys_per_s">Mkeys/s</button>
                <button type="button" class="phb-pill ${state.solvingMetric === "speedup_vs_1t_x" ? "is-active" : ""}" data-solving-metric="speedup_vs_1t_x">Speedup vs 1T</button>
              </div>
            </div>
          </div>
          ${renderLineChart(cpSeries, {
            xLabel: "Requested Solver Threads",
            yLabel: state.solvingMetric === "mkeys_per_s" ? "Construction Throughput (Mkeys/s)" : "Parallel Speedup (x vs 1T)",
            xTipLabel: "Threads",
            yTipLabel: state.solvingMetric === "mkeys_per_s" ? "Throughput" : "Speedup",
            unit: state.solvingMetric === "mkeys_per_s" ? "Mkeys/s" : "x",
            yDigits: 1,
            height: 315,
          })}
        </div>

        <div class="phb-grid-2">
          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">8\u00d7 B300 Multi-GPU <code>Chm02</code> Search Scaling (2.41M Attempts)</h3>
                <p class="phb-card-sub">Warm search scales <strong>7.65\u00d7</strong> on 8 GPUs (<code>3.97s \u2192 0.52s</code>). Candid note: cold wall time rises at 8 GPUs due to multi-device CUDA init overhead.</p>
              </div>
            </div>
            ${renderLineChart(b300Series, {
              xCategories: [1, 2, 4, 8],
              xFmt: (g) => `${g} GPU${g > 1 ? "s" : ""}`,
              xLabel: "Blackwell B300 GPU Count",
              yLabel: "Elapsed Time (seconds, lower is better)",
              xTipLabel: "GPUs",
              yTipLabel: "Elapsed",
              unit: "s",
              yDigits: 2,
            })}
          </div>

          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">Packed XOR Peeling: <code>GraphImpl3</code> vs. <code>GraphImpl2</code></h3>
                <p class="phb-card-sub">Median solve time (ms, lower is better) across key counts and thread counts. Hover for L1d miss reduction.</p>
              </div>
            </div>
            ${renderGroupedBarChart(
              giGroups,
              [
                { key: "g2", label: "GraphImpl2 (Legacy)", color: SERIES_COLORS[4] },
                { key: "g3", label: "GraphImpl3 (Packed XOR)", color: SERIES_COLORS[1] },
              ],
              { yLabel: "Solve Time (ms, lower is better)", unit: "ms", digits: 2 }
            )}
          </div>
        </div>

        <div class="phb-card">
          <div class="phb-card-hdr">
            <div>
              <h3 class="phb-card-title">Bounded Eviction Determinism: 20 Independent Random Seeds</h3>
              <p class="phb-card-sub">All ${seeds.length} independent seeds solved with <strong>${(data.solving.seed_determinism || {}).retries || 0} retries</strong> in <code>${fmtNum(seedMin, 1)}\u2013${fmtNum(seedMax, 1)} ms</code> (hover individual runs for max eviction chain depth).</p>
            </div>
          </div>
          ${renderHorizontalBarChart(
            seeds.slice(0, 10).map((s, i) => ({
              label: `Seed #${i + 1} (${s.seed.slice(0, 12)}\u2026)`,
              value: s.build_ms,
              valueLabel: `${fmtNum(s.build_ms, 1)} ms`,
              color: SERIES_COLORS[0],
              tipTitle: s.seed,
              tipRows: [
                ["Build Time", `${fmtNum(s.build_ms, 2)} ms`],
                ["Max Eviction Chain", String(s.max_chain)],
                ["Max Partition Evictions", String(s.max_part_evictions)],
              ],
            })),
            { xLabel: "Build Time (ms)", digits: 0, rowH: 21, padL: 195 }
          )}
        </div>
      `;
    }

    // ------------------------------------------------------------------------
    // Tab 5: GPU (CUDA, SMEM & cuco)
    // ------------------------------------------------------------------------
    function renderGpu() {
      const pilotRows = data.gpu.pilot_fleet.filter((r) => r.n_keys === state.gpuFleetKeys);
      const [pilotTitle, unit, digits] = {
        build_ms: ["Build time", "ms", 3],
        build_mkeys_s: ["Construction", "Mkeys/s", 1],
        probe_gprobes_s: ["Resident lookup", "Gprobes/s", 2],
      }[state.gpuFleetMetric];

      const gbSeriesColors = {
        "Pilot (persist L2)": "var(--phb-series-2)",
        "Linear controls (global)": "var(--phb-series-4)",
        "cuco maps (global)": "var(--phb-series-5)",
      };
      const gbLabelOffsets = {
        "split*": { dx: 9, dy: 4, anchor: "start" },
        "packed*": { dx: 0, dy: -11, anchor: "middle" },
        "tagged*": { dx: 10, dy: 4, anchor: "start" },
        linear5: { dx: -10, dy: -6, anchor: "end" },
        "linear5-global": { dx: 0, dy: -13, anchor: "middle" },
        map4: { dx: 10, dy: 4, anchor: "start" },
        map5: { dx: 10, dy: 12, anchor: "start" },
        map7: { dx: 10, dy: 4, anchor: "start" },
        map8: { dx: 10, dy: 4, anchor: "start" },
      };
      const gbPts = (data.gpu.gb300_join_vs_cuco || []).map((p) => {
        const off = gbLabelOffsets[p.label] || {};
        return {
          x: p.footprint_mb,
          y: p.gprobes_s,
          hwId: "nvidia-gb300",
          series: p.series,
          color: gbSeriesColors[p.series] || SERIES_COLORS[0],
          highlight: p.series.startsWith("Pilot"),
          annotate: p.label,
          annotateDx: off.dx,
          annotateDy: off.dy,
          annotateAnchor: off.anchor,
          tipTitle: `GB300 \u00b7 ${p.series} (${p.label})`,
          tipRows: [
            ["Logical Footprint", `${fmtNum(p.footprint_mb, 1)} MB`],
            ["Join Throughput", `${fmtNum(p.gprobes_s, 2)} Gprobes/s`],
          ],
        };
      });

      const kstarSeries = (data.gpu.rtx5080_kstar_curves || []).map((c, idx) => ({
        label: c.series,
        hwId: "nvidia-rtx-5080",
        color: idx === 0 ? "var(--phb-series-2)" : idx === 1 ? "var(--phb-series-4)" : SERIES_COLORS[(idx + 1) % SERIES_COLORS.length],
        dashed: idx > 0,
        points: c.points.map((pt) => ({ x: pt.k, y: pt.ms, hwId: "nvidia-rtx-5080" })),
      }));

      const chkColors = {
        "Pilot device_view": "var(--phb-series-2)",
        "Chm02 first": "var(--phb-series-1)",
        "Chm02 sector": "var(--phb-series-3)",
        "cuco::static_map": "var(--phb-series-5)",
      };
      const chkPts = (data.gpu.rtx5080_checked || [])
        .filter((p) => p.setup_ms < 120)
        .map((p) => ({
          x: p.setup_ms,
          y: p.gprobes_s,
          hwId: "nvidia-rtx-5080",
          color: chkColors[p.system] || SERIES_COLORS[0],
          highlight: p.system === "Pilot device_view",
          tipTitle: `RTX 5080 \u00b7 ${p.system} (${p.variant})`,
          tipRows: [
            ["Setup / Prep", `${fmtNum(p.setup_ms, 2)} ms`],
            ["Checked Probe Rate", `${fmtNum(p.gprobes_s, 2)} Gprobes/s`],
          ],
        }));

      // Each metric can peak at a different size or on a different system.
      const peaks = new Map();
      for (const row of data.gpu.pilot_fleet) {
        const id = row.hw_id;
        if (!peaks.has(id)) {
          peaks.set(id, {
            ...hwCatalog[id],
            hw_id: id,
            gpu: hwShortName(hwCatalog, id, row.gpu),
            build: row,
            lookup: row,
          });
        }
        const peak = peaks.get(id);
        if (row.build_mkeys_s > peak.build.build_mkeys_s) peak.build = row;
        if (row.probe_gprobes_s > peak.lookup.probe_gprobes_s) peak.lookup = row;
      }
      function peakCell(value, digits, sample, range) {
        const style = heatStyle(value, range.min, range.max, "higher");
        return `<span class="phb-heat" style="${style}">${fmtNum(value, digits)}</span>` +
          `<span class="phb-cell-sub" title="${esc(sample.environment)}">at ${fmtKeys(sample.n_keys)}</span>`;
      }
      const gpuCols = [
        {
          key: "gpu",
          label: "NVIDIA GPU",
          render: (r) => hwNameCell(r.hw_id, r.gpu, null, [
            ["Peak build", r.build.environment],
            ["Peak lookup", r.lookup.environment],
          ]),
        },
        { key: "release_year", label: "Year", num: true, fmt: (v) => (v == null ? "\u2014" : String(v)) },
        {
          key: "msrp_usd",
          label: "MSRP ($)",
          num: true,
          render: (r) => `<span title="${esc(r.msrp_scope || "")}">${esc(r.msrp_label || fmtUsd(r.msrp_usd))}</span>`,
        },
        {
          key: "build_mkeys_s",
          label: "Peak Build (Mk/s)",
          num: true,
          heat: "higher",
          getValue: (r) => r.build.build_mkeys_s,
          render: (r, range) => peakCell(r.build.build_mkeys_s, 1, r.build, range),
          tipTitle: "Device CompactPilot Construction",
          tipRows: [["Unit", "Million 64-bit keys/sec built on GPU (higher is faster)"]],
        },
        {
          key: "probe_gprobes_s",
          label: "Peak Lookup (Gp/s)",
          num: true,
          heat: "higher",
          getValue: (r) => r.lookup.probe_gprobes_s,
          render: (r, range) => peakCell(r.lookup.probe_gprobes_s, 2, r.lookup, range),
          tipTitle: "Resident GPU Lookup Throughput",
          tipRows: [["Unit", "Billion probes/sec in resident device table (higher is faster)"]],
        },
      ];

      const drvGroups = (data.gpu.driver_latency || []).map((d) => ({
        label: d.device,
        fullLabel: d.device,
        hwId: resolveSotaHwId(d.device, hwCatalog, "gpu"),
        values: { cold: d.cold_ptx_ms, repeat: d.repeat_ptx_ms, cubin: d.cubin_ms },
      }));

      return `
        <div class="phb-section-intro">
          <div>
            <h2>GPU construction and resident lookup</h2>
            <p>${data.meta.gpu_count} NVIDIA GPUs, with NVIDIA GB300 (Workstation WSL2) alongside NVIDIA GB300 (Linux ARM64). Choose a key count and compare elapsed time with throughput.</p>
          </div>
          <button type="button" class="phb-pill-badge" data-jump-tab="hardware">Inspect GPU Specs &amp; MSRP \u2192</button>
        </div>

        <div class="phb-grid-2">
          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">${data.meta.gpu_count}-GPU <code>PilotMphfCuda</code> Fleet</h3>
                <p class="phb-card-sub">Device-input 64-bit keys · 2.67 bits/key. Every packed-table digest agrees across devices.</p>
              </div>
              <div class="phb-controls" style="margin-bottom:0">
                <div class="phb-pill-group">
                  ${[1000000, 10000000, 50000000]
                    .map(
                      (n) =>
                        `<button type="button" class="phb-pill ${state.gpuFleetKeys === n ? "is-active" : ""}" data-gpu-keys="${n}">${fmtKeys(n)}</button>`
                    )
                    .join("")}
                </div>
                <div class="phb-pill-group">
                  <button type="button" class="phb-pill ${state.gpuFleetMetric === "build_mkeys_s" ? "is-active" : ""}" data-gpu-metric="build_mkeys_s">Throughput (Mkeys/s)</button>
                  <button type="button" class="phb-pill ${state.gpuFleetMetric === "build_ms" ? "is-active" : ""}" data-gpu-metric="build_ms">Time (ms)</button>
                  <button type="button" class="phb-pill ${state.gpuFleetMetric === "probe_gprobes_s" ? "is-active" : ""}" data-gpu-metric="probe_gprobes_s">Lookup</button>
                </div>
              </div>
            </div>
            ${rankChart(pilotRows, state.gpuFleetMetric, pilotTitle, unit, unit === "ms", digits)}
          </div>

          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">GB300 Join Throughput vs. Index Footprint</h3>
                <p class="phb-card-sub">Top-left is optimal. Packed Pilot persists in L2 (<strong>46.28 Gprobes/s</strong> @ 392 MB) while tight <code>cuco</code> load factors collapse to <code>2.30 Gprobes/s</code>.</p>
              </div>
            </div>
            ${renderScatterChart(gbPts, {
              connectSeries: true,
              xLabel: "Logical Index Footprint (MB, lower is better)",
              yLabel: "Join Throughput (Gprobes/s, higher is better)",
              xDigits: 0,
              yDigits: 0,
              legend: Object.entries(gbSeriesColors).map(([label, color]) => ({ label, color })),
            })}
          </div>
        </div>

        ${shardNote}
        ${lookupPanel()}
        ${cachePanel()}

        <div class="phb-grid-2">
          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">RTX 5080 Break-Even <code>K*</code> Pass Curves (Candid Crossover)</h3>
                <p class="phb-card-sub"><strong>Where <code>cuco</code> wins:</strong> for <code>K &lt; 51\u2013116</code> passes on dynamic builds, <code>cuco</code>'s near-zero setup wins. Above <code>K*</code>, Packed Pilot's lower per-pass cost pulls ahead permanently.</p>
              </div>
            </div>
            ${renderLineChart(kstarSeries, {
              xLabel: "Resident Probe Passes (K)",
              yLabel: "Total Setup + K x Pass Time (ms, lower is better)",
              xTipLabel: "Passes (K)",
              yTipLabel: "Total Time",
              unit: "ms",
              yDigits: 2,
            })}
          </div>

          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">RTX 5080 Checked Lookup &amp; Backend Prep (Top-Left Wins)</h3>
                <p class="phb-card-sub"><code>Pilot device_view</code> hits <strong>98.8\u201399.9 Gprobes/s</strong> checked vs. <code>2.6\u201322.4 Gprobes/s</code> for <code>cuco</code>; RawDog PTX emits in <code>0.148 ms</code> vs. NVRTC <code>31.5 ms</code>.</p>
              </div>
            </div>
            ${renderScatterChart(chkPts, {
              xLabel: "Setup + Compile Preparation (ms)",
              yLabel: "Checked Probe Throughput (Gprobes/s)",
              xDigits: 0,
              yDigits: 0,
              legend: Object.entries(chkColors).map(([label, color]) => ({ label, color })),
            })}
          </div>
        </div>

        <div>
          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">GPU Fleet Summary (Peak per GPU)</h3>
                <p class="phb-card-sub">One row per GPU model. CompactPilot build and resident lookup rates peak independently across the tested systems. Each rate shows the key count that produced it.</p>
              </div>
            </div>
            ${renderSortableTable("gpu_fleet", [...peaks.values()], gpuCols, state.sorts)}
          </div>

          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">CUDA Driver Load Latency (Cold PTX vs. Cached PTX vs. Cubin)</h3>
                <p class="phb-card-sub">Repeat PTX caching cuts kernel load latency from <code>11\u201336.5 ms</code> down to <code>0.09\u20130.25 ms</code>.</p>
              </div>
            </div>
            ${renderGroupedBarChart(
              drvGroups,
              [
                { key: "cold", label: "Cold PTX (ms)", color: SERIES_COLORS[4] },
                { key: "repeat", label: "Repeat PTX (ms)", color: SERIES_COLORS[0] },
                { key: "cubin", label: "Preassembled Cubin (ms)", color: SERIES_COLORS[1] },
              ],
              { yLabel: "Driver Load Latency (ms)", unit: "ms", digits: 2 }
            )}
          </div>
        </div>
      `;
    }

    // ------------------------------------------------------------------------
    // Tab 6: SOTA Competitors & Candid Boundaries
    // ------------------------------------------------------------------------
    function renderSota() {
      const cats = data.sota_explorer.categories || [];
      const cat = cats.find((c) => c.id === state.sotaCategory) || cats[0];
      if (!cat) return `<div class="phb-empty">No SOTA benchmark categories loaded.</div>`;

      const catRows = data.sota_matrix.filter((r) => r.category_id === cat.id);
      const machines = cat.machines || [];
      const kind = cat.id === "gpu_50m_and_probe" ? "gpu" : "cpu";
      const selected = catRows.filter((r) => state.sotaMachine === "all" || r.machine_id === state.sotaMachine);
      const cases = [...new Set(selected.map((r) => r.case_label))].sort();
      const rows = selected.filter((r) => state.sotaCase === "all" || r.case_label === state.sotaCase)
        .map((r) => ({ ...r, hw_id: resolveSotaHwId(r.machine_id, hwCatalog, kind) }));
      const speeds = cat.columns.filter((c) => c.key !== "bpk" && rows.some((r) => r[c.key] != null && r.bpk != null));
      const speedCol = speeds.find((c) => c.key === state.sotaMetric) || speeds[0];
      if (!rows.some((r) => r[state.sorts.sota.key] != null)) {
        // Probe-only workloads have no build time. Solve-only rows lack space.
        const metric = speedCol || cat.columns.find((c) => rows.some((r) => r[c.key] != null));
        if (metric) state.sorts.sota = { key: metric.key, dir: metric.better === "higher" ? "desc" : "asc" };
      }
      const scatterPts = rows
        .filter((r) => r.bpk != null && speedCol && r[speedCol.key] != null)
        .map((r) => {
          const cleanName = stripHtml(r.system_html);
          const boundary = r.build_boundary?.replaceAll("_", " ");
          const splitTiming = boundary && rows.length <= 8 && rows.some((other) =>
            other.system_html === r.system_html && other.build_boundary !== r.build_boundary);
          const label = cleanName.replace("PerfectHash ", "");
          return {
            x: Number(r.bpk),
            y: Number(r[speedCol.key]),
            hwId: r.hw_id,
            color: r.is_perfecthash ? "var(--phb-series-2)" : "var(--phb-series-4)",
            highlight: Boolean(r.is_perfecthash),
            annotate: rows.length <= 8 && r.is_perfecthash
              ? (splitTiming ? `${label} · ${boundary}` : label) : "",
            tipTitle: `${cleanName} · ${r.hardware}`,
            tipRows: [
              ["Workload", r.case_label],
              ...(boundary ? [["Build timing", boundary]] : []),
              ["Space", `${fmtNum(r.bpk, 2)} bits/key`],
              [speedCol.label, `${fmtNum(r[speedCol.key], speedCol.decimals || 2)} ${speedCol.unit}`],
              ...(r.chain_ns != null ? [["Serial Chain", `${fmtNum(r.chain_ns, 2)} ns/key`]] : []),
              ...(r.build_mkeys_s != null ? [["Build Speed", `${fmtNum(r.build_mkeys_s, 2)} Mkeys/s`]] : []),
            ],
          };
        });

      const sotaCols = [
        {
          key: "system_html",
          label: "System",
          getValue: (r) => stripHtml(r.system_html),
          render: (r) => r.system_html,
        },
        {
          key: "hardware",
          label: "Hardware",
          render: (r) => {
            const revision = r.source_commit && [r.source_commit_scope, r.source_commit.slice(0, 8)].filter(Boolean).join(" ");
            return hwNameCell(r.hw_id, r.hardware,
              [r.environment, r.pinned === false ? "Unpinned" : "", revision].filter(Boolean).join(" · "));
          },
        },
        { key: "case_label", label: "Workload" },
        ...(cat.columns || []).map((c) => ({
          key: c.key,
          label: `${c.label} (${c.unit})`,
          num: true,
          heat: state.sotaMachine !== "all" && state.sotaCase !== "all" &&
            (c.key !== "build_mkeys_s" || new Set(rows.map((r) => r.build_boundary)).size === 1) ? c.better : null,
          digits: c.decimals == null ? 2 : c.decimals,
        })),
        {
          key: "notes_html",
          label: "Engineering Notes",
          sortable: false,
          render: (r) => `<span class="phb-sota-notes">${r.notes_html || ""}</span>`,
        },
      ];

      return `
        <div class="phb-section-intro">
          <div>
            <h2>Cross-architecture comparisons</h2>
            <p>Explore 15 CPU platforms and 15 GPU models from the <a href="../research/#sota-cross-hardware-matrix">Research Hub</a>. Match hardware, workload, key width, misses and timing boundaries before comparing systems.</p>
          </div>
          <a class="phb-pill-badge" href="../research/#section-boundaries">View Citations in Research Hub \u2192</a>
        </div>

        <div class="phb-card">
          <div class="phb-controls">
            <div class="phb-pill-group">
              ${cats
                .map(
                  (c) =>
                    `<button type="button" class="phb-pill ${c.id === cat.id ? "is-active" : ""}" data-sota-cat="${esc(c.id)}">${esc(c.tab_label)}</button>`
                )
                .join("")}
            </div>
            ${selectField("data-sota-machine", "Hardware", state.sotaMachine,
              [["all", "All hardware"], ...machines.map((m) => [m.id, m.label])])}
            ${selectField("data-sota-case", "Workload", state.sotaCase,
              [["all", "All workloads"], ...cases.map((v) => [v, v])])}
            ${speedCol ? selectField("data-sota-metric", "Plot", speedCol.key,
              speeds.map((c) => [c.key, c.label])) : ""}
          </div>
          <h3 class="phb-card-title">${esc(cat.title)}</h3>
          <p class="phb-card-sub">${cat.takeaway_html}</p>
          <p class="phb-reading-note">${cat.method_html}</p>

          <div class="phb-highlights-strip">
            ${(cat.highlights || [])
              .map(
                (h) => `
              <div class="phb-highlight-box">
                <div class="phb-highlight-axis">${esc(h.axis)}</div>
                <div class="phb-highlight-winner">${esc(h.winner)}</div>
              </div>`
              )
              .join("")}
          </div>

          ${
            scatterPts.length > 0
              ? `<div style="margin-bottom:1rem">${renderScatterChart(scatterPts, {
                  xLabel: "Index Space Footprint (bits/key, lower is smaller)",
                  yLabel: `${speedCol.label} (${speedCol.unit}, ${speedCol.better} is better)`,
                  xDigits: 1,
                  yDigits: speedCol.decimals == null ? 1 : speedCol.decimals,
                  height: 265,
                  legend: [
                    { label: "PerfectHash", color: "var(--phb-series-2)" },
                    { label: "External SOTA Competitor", color: "var(--phb-series-4)" },
                  ],
                })}</div>`
              : ""
          }

          <p class="phb-card-sub">${rows.length} measurements · ${scatterPts.length} with both space and the plotted metric. Missing observations appear as —.</p>
          ${renderSortableTable("sota", rows, sotaCols, state.sorts)}
        </div>

        <div class="phb-callout-candid">
          <strong>Candid Engineering Boundaries \u2014 Where Other SOTA Structures Beat PerfectHash:</strong>
          Perfect hashing trades upfront static build work for branch-free <em>O</em>(1) lookups. The seven regimes below document exactly where another data structure is the stronger engineering choice\u2014with zero spin.
        </div>

        <div class="phb-boundaries-grid">
          ${(data.boundaries || [])
            .map(
              (b) => `
            <article class="phb-boundary-card">
              <div class="phb-boundary-tag">${esc(b.boundary_tag || b.toc_label)}</div>
              <h3 class="phb-boundary-title">${esc(b.title)}</h3>
              <span class="phb-boundary-winner">${esc(b.winner_label)}</span>
              <div class="phb-boundary-body">${b.body_html || ""}</div>
            </article>`
            )
            .join("")}
        </div>
      `;
    }

    // ------------------------------------------------------------------------
    // Tab 7: Use Cases (examples/) Matchups
    // ------------------------------------------------------------------------
    function renderUseCases() {
      const all = data.use_cases || [];
      const counts = {
        all: all.length,
        "perfecthash-wins": all.filter((u) => u.verdict === "perfecthash-wins").length,
        crossover: all.filter((u) => u.verdict === "crossover").length,
        "competitor-wins": all.filter((u) => u.verdict === "competitor-wins").length,
      };
      const domains = ["All", ...Array.from(new Set(all.map((u) => u.domain)))];
      const q = state.ucSearch.trim().toLowerCase();

      const filtered = all.filter((u) => {
        if (state.ucVerdict !== "all" && u.verdict !== state.ucVerdict) return false;
        if (state.ucDomain !== "All" && u.domain !== state.ucDomain) return false;
        if (q) {
          const hay = `${u.workload} ${u.domain} ${u.competitor} ${u.headline} ${u.ph_mode} ${u.caveat} ${u.example_dir}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      const tagClass = (v) =>
        v === "perfecthash-wins"
          ? "phb-tag-win"
          : v === "crossover"
            ? "phb-tag-crossover"
            : "phb-tag-competitor";

      return `
        <div class="phb-section-intro">
          <div>
            <h2>Real-World Use Cases (<code>examples/</code>) vs. Production Competitors</h2>
            <p>Every major workload in <code>examples/</code> benchmarked against its real production alternative\u2014explicitly calling out <strong>wins</strong>, <strong>regime crossovers</strong> (<code>K*</code>, hit rate, cold vs. resident), and <strong>areas where competitors remain the better choice</strong>.</p>
          </div>
          <a class="phb-pill-badge" href="../advisor/">Launch Interactive Advisor \u2192</a>
        </div>

        <div class="phb-card">
          <div class="phb-controls">
            <div class="phb-pill-group">
              <button type="button" class="phb-pill ${state.ucVerdict === "all" ? "is-active" : ""}" data-uc-verdict="all">All (${counts.all})</button>
              <button type="button" class="phb-pill ${state.ucVerdict === "perfecthash-wins" ? "is-active" : ""}" data-uc-verdict="perfecthash-wins">PerfectHash Wins (${counts["perfecthash-wins"]})</button>
              <button type="button" class="phb-pill ${state.ucVerdict === "crossover" ? "is-active" : ""}" data-uc-verdict="crossover">Crossover / Mixed (${counts.crossover})</button>
              <button type="button" class="phb-pill ${state.ucVerdict === "competitor-wins" ? "is-active" : ""}" data-uc-verdict="competitor-wins">Competitor Wins (${counts["competitor-wins"]})</button>
            </div>
            <select class="phb-select" data-uc-domain aria-label="Filter by domain">
              ${domains.map((d) => `<option value="${esc(d)}" ${d === state.ucDomain ? "selected" : ""}>Domain: ${esc(d)}</option>`).join("")}
            </select>
            <input type="search" class="phb-search" data-uc-search placeholder="Filter workloads, competitors (e.g. cuco, tiktoken)..." value="${esc(state.ucSearch)}" />
          </div>

          <div class="phb-usecase-grid">
            ${
              filtered.length
                ? filtered
                    .map(
                      (u) => `
              <article class="phb-uc-card" data-verdict="${esc(u.verdict)}">
                <div class="phb-uc-top">
                  <div>
                    <div class="phb-uc-domain">${esc(u.domain)} \u00b7 <code>${esc(u.example_dir)}</code></div>
                    <h3 class="phb-uc-title">${esc(u.workload)}</h3>
                  </div>
                  <span class="phb-tag ${tagClass(u.verdict)}">${esc(u.verdict_label)}</span>
                </div>
                <p class="phb-uc-headline">${esc(u.headline)}</p>
                <div class="phb-uc-compare">
                  <div class="phb-uc-side">
                    <strong>PerfectHash (${esc(u.ph_mode.split("(")[0].trim())})</strong>
                    ${esc(u.ph_metric)}
                  </div>
                  <div class="phb-uc-side">
                    <strong>Competitor: ${esc(u.competitor)}</strong>
                    ${esc(u.competitor_metric)}
                  </div>
                </div>
                <div class="phb-uc-caveat"><strong>Candid Boundary:</strong> ${esc(u.caveat)}</div>
                <div class="phb-uc-links">
                  <a href="${esc(u.guide_href)}">Read Guide &amp; Code \u2192</a>
                  ${u.advisor_preset ? `<a href="../advisor/?preset=${encodeURIComponent(u.advisor_preset)}">Open in Advisor \u2192</a>` : ""}
                </div>
              </article>`
                    )
                    .join("")
                : `<div class="phb-empty">No use-case matchups match your filter.</div>`
            }
          </div>
        </div>
      `;
    }

    // ------------------------------------------------------------------------
    // Tab 8: Shared Hardware Catalog (CPUs & GPUs)
    // ------------------------------------------------------------------------
    function renderHardware() {
      const cpus = hwList.filter((h) => h.kind === "cpu");
      const gpus = hwList.filter((h) => h.kind === "gpu");

      // Chart 1: CPU 31K Lookup Latency vs Release Year (2016 -> 2026)
      const yearPts = cpus
        .filter((h) => h.release_year && h.best_ns)
        .map((h) => ({
          x: h.release_year,
          y: h.best_ns,
          hwId: h.id,
          color: FAMILY_COLORS[h.family] || SERIES_COLORS[0],
          highlight: h.best_ns < 0.55 || h.release_year <= 2016,
          annotate:
            [
              "amd-epyc-9575f",
              "intel-core-i9-14900k",
              "apple-m1",
              "arm-cortex-x925-n1x",
              "arm-cortex-x925-gb10",
              "intel-xeon-e5-2698-v4",
              "arm-cortex-a78ae-orin",
            ].includes(h.id)
              ? h.short_name
              : "",
          annotateDx: ["intel-core-i9-14900k", "arm-cortex-x925-gb10"].includes(h.id) ? -9 : 9,
          annotateDy: h.id === "amd-epyc-9575f" ? -9 : h.id === "arm-cortex-x925-gb10" ? -8 : 3.5,
          annotateAnchor: ["intel-core-i9-14900k", "arm-cortex-x925-gb10"].includes(h.id) ? "end" : "start",
          tipTitle: h.name,
          tipRows: [["Best 31K Lookup", `${fmtNum(h.best_ns, 3)} ns/key (${fmtNum(h.best_gkeys_s, 2)} Gkeys/s)`]],
        }));

      // Chart 2: Price vs. Performance (Log-X MSRP vs CPU Gkeys/s)
      const valuePts = cpus
        .filter((h) => h.msrp_usd && h.best_gkeys_s)
        .map((h) => ({
          x: h.msrp_usd,
          y: h.best_gkeys_s,
          hwId: h.id,
          color: FAMILY_COLORS[h.family] || SERIES_COLORS[0],
          highlight: ["apple-m1", "intel-core-i9-14900k", "amd-epyc-9575f", "arm-cortex-a76-rpi5", "arm-cortex-x925-n1x"].includes(h.id),
          annotate:
            [
              "apple-m1",
              "intel-core-i9-14900k",
              "amd-epyc-9575f",
              "arm-cortex-a76-rpi5",
              "arm-cortex-x925-n1x",
              "arm-cortex-x925-gb10",
              "intel-xeon-6980p",
            ].includes(h.id)
              ? h.short_name
              : "",
          annotateDy: h.id === "apple-m1" ? 13 : -7,
          tipTitle: h.name,
          tipRows: [
            ["Approx. Launch MSRP", `${h.msrp_label} (${h.msrp_scope})`],
            ["Peak 31K Throughput", `${fmtNum(h.best_gkeys_s, 2)} Gkeys/s (${fmtNum(h.best_ns, 3)} ns/key)`],
          ],
        }));

      const items = hwList.filter((h) =>
        (state.hwKind === "all" || h.kind === state.hwKind) && matchesHardwareSearch(h)
      ).sort((a, b) => {
        if (state.hwSort === "year_desc") return (b.release_year || 0) - (a.release_year || 0);
        if (state.hwSort === "year_asc") return (a.release_year || 9999) - (b.release_year || 9999);
        if (state.hwSort === "msrp_asc") return (a.msrp_usd || 1e9) - (b.msrp_usd || 1e9);
        if (state.hwSort === "msrp_desc") return (b.msrp_usd || 0) - (a.msrp_usd || 0);
        if (state.hwSort === "name") return a.name.localeCompare(b.name);
        // Default: CPUs by best_ns asc, GPUs by best_build_mkeys_s desc
        if (a.kind !== b.kind) return a.kind === "cpu" ? -1 : 1;
        if (a.kind === "cpu") return (a.best_ns || 999) - (b.best_ns || 999);
        return (b.best_build_mkeys_s || 0) - (a.best_build_mkeys_s || 0);
      });

      return `
        <div class="phb-section-intro">
          <div>
            <h2>Hardware Catalog \u2014 Benchmarked CPUs &amp; GPUs (${cpus.length} CPUs \u00b7 ${gpus.length} GPUs)</h2>
            <p>Single shared source of truth powering every hardware tooltip and Year/MSRP column across the Benchmarks Hub. Approximate launch MSRPs reflect 1KU tray CPU pricing, Founders/workstation GPU MSRP, or base system MSRP where SoCs (Apple M1, GB10, Pi 5, Jetson Orin) are not sold standalone.</p>
          </div>
        </div>

        <div class="phb-grid-2">
          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">10-Year CPU Lookup Progression (2016 \u2192 2026)</h3>
                <p class="phb-card-sub">Best single-thread 31K lookup latency (<code>ns/key</code>, lower is faster) by launch year. Hover any dot or label for full CPU profile &amp; narrative.</p>
              </div>
            </div>
            ${renderScatterChart(yearPts, {
              minX: 2015.4,
              maxX: 2026.8,
              xTickValues: [2016, 2018, 2020, 2022, 2024, 2026],
              xFmt: (v) => String(Math.round(v)),
              xLabel: "Release Year",
              yLabel: "Best 31K Lookup (ns/key, lower is better)",
              yDigits: 2,
              legend: ["AMD x86-64", "Intel x86-64", "Apple Silicon", "ARM64"].map((k) => ({
                label: k,
                color: FAMILY_COLORS[k],
              })),
            })}
          </div>

          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">CPU Value Frontier: Launch MSRP vs. Throughput (Log-X)</h3>
                <p class="phb-card-sub">Top-left = highest single-thread lookups per dollar (e.g., <code>$699</code> M1 &amp; <code>$589</code> Core i9-14900K rivaling <code>$11.7K</code> server silicon).</p>
              </div>
            </div>
            ${renderScatterChart(valuePts, {
              logX: true,
              xFmt: fmtUsd,
              xLabel: "Approx. Launch MSRP ($USD, log scale)",
              yLabel: "Peak 31K Throughput (Gkeys/s, higher is better)",
              yDigits: 2,
              legend: ["AMD x86-64", "Intel x86-64", "Apple Silicon", "ARM64"].map((k) => ({
                label: k,
                color: FAMILY_COLORS[k],
              })),
            })}
          </div>
        </div>

        <div class="phb-card">
          <div class="phb-controls">
            <div class="phb-pill-group">
              <button type="button" class="phb-pill ${state.hwKind === "all" ? "is-active" : ""}" data-hw-kind="all">All Hardware (${hwList.length})</button>
              <button type="button" class="phb-pill ${state.hwKind === "cpu" ? "is-active" : ""}" data-hw-kind="cpu">CPUs (${cpus.length})</button>
              <button type="button" class="phb-pill ${state.hwKind === "gpu" ? "is-active" : ""}" data-hw-kind="gpu">GPUs (${gpus.length})</button>
            </div>
            <select class="phb-select" data-hw-sort aria-label="Sort hardware cards">
              <option value="perf" ${state.hwSort === "perf" ? "selected" : ""}>Sort: Best Performance</option>
              <option value="year_desc" ${state.hwSort === "year_desc" ? "selected" : ""}>Sort: Newest Release Year</option>
              <option value="year_asc" ${state.hwSort === "year_asc" ? "selected" : ""}>Sort: Oldest Release Year</option>
              <option value="msrp_asc" ${state.hwSort === "msrp_asc" ? "selected" : ""}>Sort: Lowest Launch MSRP</option>
              <option value="msrp_desc" ${state.hwSort === "msrp_desc" ? "selected" : ""}>Sort: Highest Launch MSRP</option>
              <option value="name" ${state.hwSort === "name" ? "selected" : ""}>Sort: Name (A-Z)</option>
            </select>
            <input type="search" class="phb-search" data-hw-search placeholder="Filter CPUs, GPUs, uArch, ISA (e.g. Zen 5, M1, Blackwell)..." value="${esc(state.hwSearch)}" />
          </div>

          <div class="phb-hw-grid">
            ${
              items.length
                ? items
                    .map((h) => {
                      const focused = state.focusHw === h.id ? " is-focused" : "";
                      const metrics =
                        h.kind === "cpu"
                          ? [
                              h.best_ns != null ? `31K: ${fmtNum(h.best_ns, 3)} ns (${fmtNum(h.best_gkeys_s, 2)} Gk/s)` : "",
                              h.jit_warm_us != null ? `RawDog JIT: ${fmtNum(h.jit_warm_us, 1)} \u00b5s` : "",
                              h.hk_best_gkeys_s != null ? `HashKeys: ${fmtNum(h.hk_best_gkeys_s, 2)} Gk/s` : "",
                              h.pilot_31k_ns != null ? `Pilot 31K: ${fmtNum(h.pilot_31k_ns, 3)} ns` : "",
                            ].filter(Boolean)
                          : [
                              h.best_build_mkeys_s != null ? `Peak Build: ${fmtNum(h.best_build_mkeys_s, 1)} Mkeys/s` : "",
                              h.best_probe_gprobes_s != null ? `Resident Probe: ${fmtNum(h.best_probe_gprobes_s, 2)} Gprobes/s` : "",
                            ].filter(Boolean);
                      return `
                <article class="phb-hw-card${focused}" id="hw-card-${esc(h.id)}" data-kind="${esc(h.kind)}">
                  <div class="phb-hw-card-top">
                    <div>
                      <div class="phb-hw-card-eyebrow">${esc(h.kind.toUpperCase())} \u00b7 ${esc(h.segment)}</div>
                      <h3 class="phb-hw-card-title">${hwNameCell(h.id, h.name)}</h3>
                    </div>
                    <div class="phb-hw-badges">
                      ${h.release_year ? `<span class="phb-tag">${esc(h.release_year)}</span>` : ""}
                      <span class="phb-tag phb-tag-arch" title="${esc(h.msrp_scope || "")}">${esc(h.msrp_label || fmtUsd(h.msrp_usd))}</span>
                    </div>
                  </div>
                  <div class="phb-hw-specs">
                    <div class="phb-hw-spec-item"><strong>Architecture &amp; Node</strong>${esc(h.architecture)}${h.process_node ? " \u00b7 " + esc(h.process_node) : ""}</div>
                    <div class="phb-hw-spec-item"><strong>Launch Price Scope</strong>${esc(h.msrp_scope || "\u2014")}</div>
                    <div class="phb-hw-spec-item"><strong>Cores &amp; Clocks</strong>${esc(h.cores_spec)}${h.clock_spec ? " (" + esc(h.clock_spec) + ")" : ""}</div>
                    <div class="phb-hw-spec-item"><strong>Cache Hierarchy</strong>${esc(h.cache_spec || h.observed_cache || "\u2014")}</div>
                    <div class="phb-hw-spec-item"><strong>ISA / Vector</strong>${esc(h.isa_spec || "\u2014")}</div>
                    <div class="phb-hw-spec-item"><strong>Memory &amp; TDP</strong>${esc(h.memory_tdp || "\u2014")}</div>
                  </div>
                  ${
                    metrics.length
                      ? `<div class="phb-hw-metrics">${metrics.map((m) => `<span class="phb-hw-metric-chip">${esc(m)}</span>`).join("")}</div>`
                      : ""
                  }
                  ${h.narrative ? `<p class="phb-hw-narrative">${esc(h.narrative)}</p>` : ""}
                </article>`;
                    })
                    .join("")
                : `<div class="phb-empty">No hardware profiles match your filter.</div>`
            }
          </div>
        </div>
      `;
    }

    // ------------------------------------------------------------------------
    // Master Render & Event Delegation
    // ------------------------------------------------------------------------
    function render() {
      hideTooltip();
      let panelHtml = "";
      if (state.tab === "overview") panelHtml = renderOverview();
      else if (state.tab === "scalar") panelHtml = renderScalar();
      else if (state.tab === "simd") panelHtml = renderSimd();
      else if (state.tab === "solving") panelHtml = renderSolving();
      else if (state.tab === "gpu") panelHtml = renderGpu();
      else if (state.tab === "sota") panelHtml = renderSota();
      else if (state.tab === "usecases") panelHtml = renderUseCases();
      else if (state.tab === "hardware") panelHtml = renderHardware();

      container.innerHTML = `
        <nav class="phb-subnav" aria-label="Benchmarks sections">
          <div class="phb-subnav-inner">
            <div class="phb-tabs" role="tablist">
              ${TABS.map(
                (t) => `
                <button type="button" role="tab" aria-selected="${state.tab === t.id ? "true" : "false"}" class="phb-tab-btn ${state.tab === t.id ? "is-active" : ""}" data-tab="${esc(t.id)}">
                  <span>${esc(t.label)}</span>
                  <span class="phb-tab-count">${esc(t.count)}</span>
                </button>`
              ).join("")}
            </div>
            <div class="phb-subnav-links">
              <a class="phb-subnav-ext" href="${esc(data.meta.benchmarks_repo_url)}" target="_blank" rel="noopener" title="perfecthash-benchmarks @ ${esc(data.meta.benchmarks_repo_short_commit)}">Benchmarks Repo \u2197</a>
              <a class="phb-subnav-ext" href="data.json">JSON</a>
            </div>
          </div>
        </nav>

        <div class="phb-main">
          <header class="phb-hero">
            <div>
              <div class="phb-eyebrow">Empirical Performance &amp; SOTA Comparisons</div>
              <h1>PerfectHash Benchmarks</h1>
              <p class="phb-hero-sub">Compare <strong>${data.meta.platform_count} CPU and OS profiles</strong>, <strong>${data.meta.gpu_count} NVIDIA GPU models</strong> and <strong>${data.meta.sota_rows.toLocaleString()} SOTA rows</strong>. Explore where each method wins across ${data.meta.usecase_count} use cases.</p>
            </div>
            <div class="phb-provenance-pills">
              <button type="button" class="phb-pill-badge" data-jump-tab="hardware">Hardware Catalog (${hwList.length}) \u2192</button>
              <a class="phb-pill-badge" href="${esc(data.meta.benchmarks_repo_url)}" target="_blank" rel="noopener">perfecthash-benchmarks \u2197</a>
              <a class="phb-pill-badge" href="../user-guide/when-to-use/">When &amp; When Not to Use \u2192</a>
            </div>
          </header>

          <section role="tabpanel">${panelHtml}</section>
        </div>
      `;

      bindEvents();
      bindTooltips(container, hwCatalog);

      if (state.tab === "hardware" && state.focusHw) {
        const card = container.querySelector(`#hw-card-${CSS.escape(state.focusHw)}`);
        if (card) {
          requestAnimationFrame(() => card.scrollIntoView({ behavior: "smooth", block: "center" }));
        }
      }
    }

    function bindEvents() {
      container.querySelectorAll("[data-fleet]").forEach((control) => {
        const select = control.tagName === "SELECT";
        control.addEventListener(select ? "change" : "click", () => {
          const key = control.dataset.fleet;
          const value = select ? control.value : control.dataset.value;
          state[key] = typeof state[key] === "number" ? Number(value) : value;
          if (key === "lookupFamily") delete state.sorts.runtime;
          render();
        });
      });
      container.querySelectorAll("[data-tab]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.tab = btn.getAttribute("data-tab");
          state.focusHw = "";
          updateHash();
          render();
          window.scrollTo({ top: 0, behavior: "smooth" });
        });
      });

      container.querySelectorAll("[data-jump-tab]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const target = btn.getAttribute("data-jump-tab");
          if (target) {
            state.tab = target;
            state.focusHw = "";
            updateHash();
            render();
            window.scrollTo({ top: 0, behavior: "smooth" });
          }
        });
      });

      container.querySelectorAll("[data-hw-jump]").forEach((btn) => {
        btn.addEventListener("click", (event) => {
          event.stopPropagation();
          const targetHw = btn.getAttribute("data-hw-jump");
          if (targetHw && hwCatalog[targetHw]) {
            focusHardware(targetHw);
            updateHash();
            render();
          }
        });
      });

      container.querySelectorAll("[data-arch-filter]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.archFilter = btn.getAttribute("data-arch-filter");
          render();
        });
      });

      container.querySelectorAll("[data-overview-metric]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.overviewMetric = btn.getAttribute("data-overview-metric");
          render();
        });
      });

      container.querySelectorAll("[data-overview-view]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.overviewTableView = btn.getAttribute("data-overview-view");
          render();
        });
      });

      const scaleSel = container.querySelector("[data-scale-cpu]");
      if (scaleSel) {
        scaleSel.addEventListener("change", () => {
          state.scaleCpu = scaleSel.value;
          render();
        });
      }

      container.querySelectorAll("[data-solving-keys]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.solvingKeys = Number(btn.getAttribute("data-solving-keys"));
          render();
        });
      });

      container.querySelectorAll("[data-solving-metric]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.solvingMetric = btn.getAttribute("data-solving-metric");
          render();
        });
      });

      container.querySelectorAll("[data-gpu-keys]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.gpuFleetKeys = Number(btn.getAttribute("data-gpu-keys"));
          render();
        });
      });

      container.querySelectorAll("[data-gpu-metric]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.gpuFleetMetric = btn.getAttribute("data-gpu-metric");
          render();
        });
      });

      container.querySelectorAll("[data-sota-cat]").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectSotaCategory(btn.getAttribute("data-sota-cat"));
          updateHash();
          render();
        });
      });

      for (const [attr, key] of [["machine", "sotaMachine"], ["case", "sotaCase"], ["metric", "sotaMetric"]]) {
        container.querySelector(`[data-sota-${attr}]`)?.addEventListener("change", (event) => {
          state[key] = event.target.value;
          if (key === "sotaMachine") state.sotaCase = "all";
          render();
        });
      }

      container.querySelectorAll("[data-uc-verdict]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.ucVerdict = btn.getAttribute("data-uc-verdict");
          render();
        });
      });

      const domSel = container.querySelector("[data-uc-domain]");
      if (domSel) {
        domSel.addEventListener("change", () => {
          state.ucDomain = domSel.value;
          render();
        });
      }

      const ucSearch = container.querySelector("[data-uc-search]");
      if (ucSearch) {
        ucSearch.addEventListener("input", () => {
          const pos = ucSearch.selectionStart;
          state.ucSearch = ucSearch.value;
          render();
          const refreshed = container.querySelector("[data-uc-search]");
          if (refreshed) {
            refreshed.focus();
            if (pos != null) refreshed.setSelectionRange(pos, pos);
          }
        });
      }

      container.querySelectorAll("[data-hw-kind]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.hwKind = btn.getAttribute("data-hw-kind");
          state.focusHw = "";
          updateHash();
          render();
        });
      });

      const hwSort = container.querySelector("[data-hw-sort]");
      if (hwSort) {
        hwSort.addEventListener("change", () => {
          state.hwSort = hwSort.value;
          render();
        });
      }

      const hwSearch = container.querySelector("[data-hw-search]");
      if (hwSearch) {
        hwSearch.addEventListener("input", () => {
          const pos = hwSearch.selectionStart;
          state.hwSearch = hwSearch.value;
          state.focusHw = "";
          updateHash();
          render();
          const refreshed = container.querySelector("[data-hw-search]");
          if (refreshed) {
            refreshed.focus();
            if (pos != null) refreshed.setSelectionRange(pos, pos);
          }
        });
      }

      container.querySelectorAll("th[data-sort-table]").forEach((th) => {
        th.addEventListener("click", () => {
          const tid = th.getAttribute("data-sort-table");
          const key = th.getAttribute("data-sort-key");
          const defDir = th.getAttribute("data-sort-default") || "asc";
          const cur = state.sorts[tid];
          if (cur && cur.key === key) {
            state.sorts[tid] = { key, dir: cur.dir === "asc" ? "desc" : "asc" };
          } else {
            state.sorts[tid] = { key, dir: defDir };
          }
          render();
        });
      });
    }

    const obs = new MutationObserver(() => render());
    obs.observe(document.body, { attributes: true, attributeFilter: ["class"] });
    window.addEventListener("hashchange", () => {
      syncFromHash();
      render();
    });

    function syncTopNavHeight() {
      const nav = document.querySelector("#quarto-header .navbar");
      if (nav) {
        const h = Math.round(nav.getBoundingClientRect().height);
        if (h > 30) container.style.setProperty("--phb-top-nav-h", `${h}px`);
      }
    }
    syncTopNavHeight();
    window.addEventListener("resize", syncTopNavHeight);
    window.matchMedia?.("(max-width: 560px)")?.addEventListener?.("change", render);

    render();
  }

  document.addEventListener("DOMContentLoaded", function () {
    const root = document.querySelector("[data-ph-benchmarks-hub]");
    if (!root) return;
    const data = globalThis.PERFECTHASH_BENCHMARKS_DATA;
    if (!data) {
      root.innerHTML = `<div class="phb-empty">Benchmarks dataset failed to load. Check <code>assets/benchmarks-data.js</code>.</div>`;
      return;
    }
    mountBenchmarksHub(root, data);
  });
})();
