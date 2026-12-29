// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
// Interactive Benchmarks & SOTA Performance Explorer (/benchmarks/)

(function () {
  "use strict";

  const CURATED_HASHES = [
    { key: "MultiplyShiftRX", short: "MSRX" },
    { key: "MultiplyShiftR", short: "MSR" },
    { key: "XorShiftMultiplyRX", short: "XSMRX" },
    { key: "Mulshrolate2RX", short: "M2RX" },
    { key: "MultiplyXorShiftMultiplyRX", short: "MXSMRX" },
    { key: "Mulshrolate4RX", short: "M4RX" },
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
    // score: 1 = best, 0 = worst
    const score = better === "higher" ? t : 1 - t;
    const dark = isDark();
    let r, g, b, alpha;
    if (score >= 0.5) {
      const u = (score - 0.5) * 2;
      // amber -> emerald/teal
      r = Math.round(245 + (16 - 245) * u);
      g = Math.round(158 + (185 - 158) * u);
      b = Math.round(11 + (129 - 11) * u);
      alpha = dark ? 0.24 : 0.17;
    } else {
      const u = score * 2;
      // rose -> amber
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

  function showTooltip(evt, title, rows) {
    const el = getTooltip();
    const body = (rows || [])
      .map(
        ([k, v]) =>
          `<div class="phb-tooltip-row"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`
      )
      .join("");
    el.innerHTML = `<div class="phb-tooltip-title">${esc(title)}</div>${body}`;
    el.classList.add("is-visible");
    moveTooltip(evt);
  }

  function moveTooltip(evt) {
    const el = getTooltip();
    const pad = 14;
    const w = el.offsetWidth || 240;
    const h = el.offsetHeight || 90;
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

  function bindChartTooltips(root) {
    root.querySelectorAll("[data-tip-title]").forEach((node) => {
      node.addEventListener("mouseenter", (e) => {
        let rows = [];
        try {
          rows = JSON.parse(node.getAttribute("data-tip-rows") || "[]");
        } catch (_) {
          rows = [];
        }
        showTooltip(e, node.getAttribute("data-tip-title") || "", rows);
      });
      node.addEventListener("mousemove", moveTooltip);
      node.addEventListener("mouseleave", hideTooltip);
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
    const width = opts.width || 920;
    const padL = opts.padL || 235;
    const padR = opts.padR || 90;
    const padT = 18;
    const padB = 34;
    const rowH = opts.rowH || 27;
    const barH = Math.max(12, rowH - 9);
    const height = padT + padB + items.length * rowH;
    const plotW = width - padL - padR;
    const maxVal = niceMax(Math.max(...items.map((d) => d.value)));
    const ticks = 5;

    let svg = `<svg class="phb-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(opts.ariaLabel || "Bar chart")}">`;
    // Grid + X axis ticks
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const x = padL + frac * plotW;
      const tv = maxVal * frac;
      svg += `<line class="phb-grid-line" x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${height - padB}"/>`;
      svg += `<text x="${x.toFixed(1)}" y="${height - padB + 16}" text-anchor="middle">${esc(opts.tickFmt ? opts.tickFmt(tv) : fmtNum(tv, opts.digits == null ? 2 : opts.digits))}</text>`;
    }
    svg += `<line class="phb-axis-line" x1="${padL}" y1="${padT}" x2="${padL}" y2="${height - padB}"/>`;
    if (opts.xLabel) {
      svg += `<text x="${(padL + plotW / 2).toFixed(1)}" y="${height - 3}" text-anchor="middle">${esc(opts.xLabel)}</text>`;
    }

    items.forEach((item, idx) => {
      const y = padT + idx * rowH;
      const bw = Math.max(2, (item.value / maxVal) * plotW);
      const label = item.label.length > 32 ? item.label.slice(0, 31) + "\u2026" : item.label;
      const tipRows = esc(JSON.stringify(item.tipRows || []));
      svg += `<text class="phb-svg-label" x="${padL - 10}" y="${(y + rowH / 2 + 4).toFixed(1)}" text-anchor="end">${esc(label)}</text>`;
      svg += `<rect class="phb-bar" x="${padL}" y="${(y + (rowH - barH) / 2).toFixed(1)}" width="${bw.toFixed(1)}" height="${barH}" rx="4" fill="${item.color || SERIES_COLORS[0]}" data-tip-title="${esc(item.tipTitle || item.label)}" data-tip-rows="${tipRows}"/>`;
      svg += `<text class="phb-svg-val" x="${(padL + bw + 7).toFixed(1)}" y="${(y + rowH / 2 + 4).toFixed(1)}">${esc(item.valueLabel)}</text>`;
    });

    svg += `</svg>`;
    return `<div class="phb-chart-wrap">${svg}</div>`;
  }

  function renderGroupedBarChart(groups, seriesDefs, opts) {
    if (!groups.length) return `<div class="phb-empty">No matching data.</div>`;
    const width = opts.width || 760;
    const height = opts.height || 310;
    const padL = 58;
    const padR = 20;
    const padT = 20;
    const padB = 64;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;
    const allVals = [];
    groups.forEach((g) => {
      seriesDefs.forEach((s) => {
        const v = g.values[s.key];
        if (v != null && v > 0) allVals.push(v);
      });
    });
    const maxVal = niceMax(Math.max(...allVals, 1));
    const ticks = 4;

    let svg = `<svg class="phb-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(opts.ariaLabel || "Grouped bar chart")}">`;
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const y = padT + plotH - frac * plotH;
      const tv = maxVal * frac;
      svg += `<line class="phb-grid-line" x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}"/>`;
      svg += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end">${esc(fmtNum(tv, opts.digits == null ? 2 : opts.digits))}</text>`;
    }
    svg += `<line class="phb-axis-line" x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}"/>`;
    if (opts.yLabel) {
      svg += `<text x="14" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90 14 ${(padT + plotH / 2).toFixed(1)})">${esc(opts.yLabel)}</text>`;
    }

    const gw = plotW / groups.length;
    const innerPad = gw * 0.14;
    const availW = gw - innerPad * 2;
    const bw = Math.max(6, Math.min(26, availW / seriesDefs.length - 3));
    const clusterW = bw * seriesDefs.length + 3 * (seriesDefs.length - 1);

    groups.forEach((g, gIdx) => {
      const cx = padL + gIdx * gw + gw / 2;
      const startX = cx - clusterW / 2;
      seriesDefs.forEach((s, sIdx) => {
        const val = g.values[s.key];
        if (val == null) return;
        const bh = Math.max(2, (val / maxVal) * plotH);
        const x = startX + sIdx * (bw + 3);
        const y = padT + plotH - bh;
        const tipRows = esc(
          JSON.stringify([
            [s.label, `${fmtNum(val, opts.digits == null ? 3 : opts.digits)} ${opts.unit || ""}`.trim()],
            ...(g.extraTip || []),
          ])
        );
        svg += `<rect class="phb-bar" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${s.color}" data-tip-title="${esc(g.fullLabel || g.label)}" data-tip-rows="${tipRows}"/>`;
      });
      const lbl = g.label.length > 16 ? g.label.slice(0, 15) + "\u2026" : g.label;
      svg += `<text class="phb-svg-label" x="${cx.toFixed(1)}" y="${padT + plotH + 17}" text-anchor="middle">${esc(lbl)}</text>`;
      if (g.subLabel) {
        svg += `<text x="${cx.toFixed(1)}" y="${padT + plotH + 31}" text-anchor="middle">${esc(g.subLabel)}</text>`;
      }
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
    const height = opts.height || 320;
    const padL = 64;
    const padR = 26;
    const padT = 20;
    const padB = 46;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const logX = Boolean(opts.logX);
    const logY = Boolean(opts.logY);
    const xs = points.map((p) => p.x).filter((v) => v != null && (!logX || v > 0));
    const ys = points.map((p) => p.y).filter((v) => v != null && (!logY || v > 0));
    if (!xs.length || !ys.length) return `<div class="phb-empty">Insufficient data for scatter plot.</div>`;

    const minX = logX ? Math.pow(10, Math.floor(Math.log10(Math.min(...xs)))) : Math.min(0, Math.min(...xs));
    const maxX = logX ? Math.pow(10, Math.ceil(Math.log10(Math.max(...xs)))) : niceMax(Math.max(...xs) * 1.08);
    const minY = logY ? Math.pow(10, Math.floor(Math.log10(Math.min(...ys)))) : 0;
    const maxY = logY ? Math.pow(10, Math.ceil(Math.log10(Math.max(...ys)))) : niceMax(Math.max(...ys) * 1.1);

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

    // Y grid
    const yTicks = 4;
    for (let i = 0; i <= yTicks; i++) {
      const frac = i / yTicks;
      const y = padT + plotH - frac * plotH;
      const tv = logY ? Math.pow(10, Math.log10(minY) + frac * (Math.log10(maxY) - Math.log10(minY))) : minY + frac * (maxY - minY);
      svg += `<line class="phb-grid-line" x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}"/>`;
      svg += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end">${esc(opts.yFmt ? opts.yFmt(tv) : fmtNum(tv, opts.yDigits == null ? 1 : opts.yDigits))}</text>`;
    }

    // X grid
    if (logX) {
      const lo = Math.round(Math.log10(minX));
      const hi = Math.round(Math.log10(maxX));
      for (let e = lo; e <= hi; e++) {
        const tv = Math.pow(10, e);
        const x = sx(tv);
        svg += `<line class="phb-grid-line" x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}"/>`;
        svg += `<text x="${x.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle">${esc(opts.xFmt ? opts.xFmt(tv) : fmtKeys(tv))}</text>`;
      }
    } else {
      const xTicks = 5;
      for (let i = 0; i <= xTicks; i++) {
        const frac = i / xTicks;
        const x = padL + frac * plotW;
        const tv = minX + frac * (maxX - minX);
        svg += `<line class="phb-grid-line" x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}"/>`;
        svg += `<text x="${x.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle">${esc(opts.xFmt ? opts.xFmt(tv) : fmtNum(tv, opts.xDigits == null ? 0 : opts.xDigits))}</text>`;
      }
    }

    svg += `<line class="phb-axis-line" x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}"/>`;
    svg += `<line class="phb-axis-line" x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}"/>`;
    if (opts.xLabel) {
      svg += `<text x="${(padL + plotW / 2).toFixed(1)}" y="${height - 5}" text-anchor="middle">${esc(opts.xLabel)}</text>`;
    }
    if (opts.yLabel) {
      svg += `<text x="15" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90 15 ${(padT + plotH / 2).toFixed(1)})">${esc(opts.yLabel)}</text>`;
    }

    // Optional connecting lines by series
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

    // Points
    points.forEach((p) => {
      if (p.x == null || p.y == null || (logX && p.x <= 0) || (logY && p.y <= 0)) return;
      const cx = sx(p.x);
      const cy = sy(p.y);
      const r = p.highlight ? 7 : 5.5;
      const tipRows = esc(JSON.stringify(p.tipRows || []));
      if (p.highlight) {
        svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r + 3.5}" fill="none" stroke="${p.color}" stroke-width="1.6" stroke-opacity="0.5"/>`;
      }
      svg += `<circle class="phb-dot" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${p.color}" stroke="var(--phb-bg)" stroke-width="1.5" data-tip-title="${esc(p.tipTitle || p.label)}" data-tip-rows="${tipRows}"/>`;
      if (p.annotate) {
        const dx = p.annotateDx != null ? p.annotateDx : 9;
        const dy = p.annotateDy != null ? p.annotateDy : 3;
        const anchor = p.annotateAnchor || "start";
        svg += `<text class="phb-svg-label" x="${(cx + dx).toFixed(1)}" y="${(cy + dy).toFixed(1)}" text-anchor="${anchor}">${esc(p.annotate)}</text>`;
      }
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
    const height = opts.height || 310;
    const padL = 62;
    const padR = 26;
    const padT = 20;
    const padB = 46;
    const plotW = width - padL - padR;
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

    const sx = (xVal) => {
      if (xCats) {
        const idx = xCats.indexOf(xVal);
        const pos = idx === -1 ? 0 : idx;
        return padL + (pos / Math.max(1, xCats.length - 1)) * plotW;
      }
      return padL + ((xVal - minX) / Math.max(1e-6, maxX - minX)) * plotW;
    };
    const sy = (yVal) => padT + plotH - ((yVal - minY) / Math.max(1e-6, maxY - minY)) * plotH;

    let svg = `<svg class="phb-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(opts.ariaLabel || "Line chart")}">`;

    // Y grid
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const y = padT + plotH - frac * plotH;
      const tv = minY + frac * (maxY - minY);
      svg += `<line class="phb-grid-line" x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}"/>`;
      svg += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end">${esc(fmtNum(tv, opts.yDigits == null ? 1 : opts.yDigits))}</text>`;
    }

    // X ticks
    const tickVals = xCats || Array.from(new Set(allX)).sort((a, b) => a - b);
    const step = tickVals.length > 8 ? Math.ceil(tickVals.length / 7) : 1;
    tickVals.forEach((xv, i) => {
      if (i % step !== 0 && i !== tickVals.length - 1) return;
      const x = sx(xv);
      svg += `<line class="phb-grid-line" x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}"/>`;
      svg += `<text x="${x.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle">${esc(opts.xFmt ? opts.xFmt(xv) : String(xv))}</text>`;
    });

    svg += `<line class="phb-axis-line" x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}"/>`;
    svg += `<line class="phb-axis-line" x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}"/>`;
    if (opts.xLabel) svg += `<text x="${(padL + plotW / 2).toFixed(1)}" y="${height - 5}" text-anchor="middle">${esc(opts.xLabel)}</text>`;
    if (opts.yLabel) svg += `<text x="15" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90 15 ${(padT + plotH / 2).toFixed(1)})">${esc(opts.yLabel)}</text>`;

    validSeries.forEach((s) => {
      const pts = s.points.slice().sort((a, b) => (xCats ? xCats.indexOf(a.x) - xCats.indexOf(b.x) : a.x - b.x));
      const d = pts.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
      svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.dashed ? 2.1 : 2.6}" ${s.dashed ? 'stroke-dasharray="6 4"' : ""}/>`;
      pts.forEach((p) => {
        const cx = sx(p.x);
        const cy = sy(p.y);
        const tipRows = esc(
          JSON.stringify([
            [opts.xTipLabel || "X", opts.xFmt ? opts.xFmt(p.x) : String(p.x)],
            [opts.yTipLabel || "Value", `${fmtNum(p.y, opts.yDigits == null ? 2 : opts.yDigits)} ${opts.unit || ""}`.trim()],
            ...(p.extraTip || []),
          ])
        );
        svg += `<circle class="phb-dot" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="${s.color}" stroke="var(--phb-bg)" stroke-width="1.4" data-tip-title="${esc(s.label)}" data-tip-rows="${tipRows}"/>`;
      });
    });

    svg += `</svg>`;
    const legend = `<div class="phb-legend">${validSeries
      .map(
        (s) =>
          `<span class="phb-legend-item"><span class="phb-legend-swatch" style="background:${s.color}"></span>${esc(s.label)}</span>`
      )
      .join("")}</div>`;
    return `${legend}<div class="phb-chart-wrap">${svg}</div>`;
  }

  // ==========================================================================
  // Reusable Sortable Heat-Mapped Table Builder
  // ==========================================================================

  function renderSortableTable(tableId, rows, columns, sortState) {
    const st = sortState[tableId] || { key: columns[0].key, dir: columns[0].defaultDir || "asc" };
    const colDef = columns.find((c) => c.key === st.key) || columns[0];

    // Precompute heat ranges per numeric heat column
    const ranges = {};
    columns.forEach((c) => {
      if (!c.heat) return;
      const vals = rows.map((r) => (c.getValue ? c.getValue(r) : r[c.key])).filter((v) => v != null && !Number.isNaN(Number(v))).map(Number);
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
        return `<th class="${cls}" data-sort-table="${esc(tableId)}" data-sort-key="${esc(c.key)}" data-sort-default="${esc(c.defaultDir || "asc")}">${esc(c.label)}${c.sortable !== false ? `<span class="phb-sort-ind">${arrow}</span>` : ""}</th>`;
      })
      .join("");

    const tbody = sorted.length
      ? sorted
          .map((row) => {
            const trCls = row.is_perfecthash ? ' class="is-ph-row"' : "";
            const tds = columns
              .map((c) => {
                const rawVal = c.getValue ? c.getValue(row) : row[c.key];
                const cls = c.num ? ' class="is-num"' : "";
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
            return `<tr${trCls}>${tds}</tr>`;
          })
          .join("")
      : `<tr><td colspan="${columns.length}" class="phb-empty">No rows match the current filter.</td></tr>`;

    return `<div class="phb-table-wrap"><table class="phb-table"><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table></div>`;
  }

  // ==========================================================================
  // Main App Controller
  // ==========================================================================

  function mountBenchmarksHub(container, data) {
    const TABS = [
      { id: "overview", label: "Overview", count: data.leaderboard.length },
      { id: "scalar", label: "Scalar & JIT", count: data.scalar_jit.tiers.length },
      { id: "simd", label: "Vector / SIMD", count: data.simd_vector.hashkeys.length },
      { id: "solving", label: "Solving", count: "CPU+GPU" },
      { id: "gpu", label: "GPU (CUDA)", count: `${data.meta.gpu_count} GPUs` },
      { id: "sota", label: "SOTA & Limits", count: data.sota_matrix.length },
      { id: "usecases", label: "Use Cases", count: data.use_cases.length },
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
      sotaCategory: (data.sota_explorer.categories[0] || {}).id || "caller_id_100k",
      sotaMachine: "all",
      ucVerdict: "all",
      ucDomain: "All",
      ucSearch: "",
      sorts: {
        leaderboard: { key: "best_ns", dir: "asc" },
        leaderboard_hashes: { key: "best_ns", dir: "asc" },
        tiers: { key: "rawdog_simd_ns", dir: "asc" },
        hashkeys: { key: "best_ns", dir: "asc" },
        simd_widths: { key: "rawdog_x16_ns", dir: "asc" },
        gpu_fleet: { key: "build_mkeys_s", dir: "desc" },
        sota: { key: "batch_ns", dir: "asc" },
      },
    };

    // Parse initial hash state (#tab=gpu or #tab-gpu)
    function syncFromHash() {
      const h = (window.location.hash || "").replace(/^#/, "");
      if (!h) return;
      if (h.startsWith("tab-")) {
        const cand = h.slice(4);
        if (TABS.some((t) => t.id === cand)) state.tab = cand;
        return;
      }
      const params = new URLSearchParams(h);
      const t = params.get("tab");
      if (t && TABS.some((x) => x.id === t)) state.tab = t;
      const cat = params.get("cat");
      if (cat && data.sota_explorer.categories.some((c) => c.id === cat)) state.sotaCategory = cat;
    }

    function updateHash() {
      const next = state.tab === "overview" ? "" : `#tab=${state.tab}`;
      if (window.location.hash !== next) {
        try {
          window.history.replaceState(null, "", next || window.location.pathname + window.location.search);
        } catch (_) {
          // ignore on file://
        }
      }
    }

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
        .map((r) => ({
          label: `${r.cpu_model} (${r.os})`,
          value: Number(r[state.overviewMetric]),
          valueLabel: `${fmtNum(r[state.overviewMetric], mDef.digits)} ${mDef.unit}`,
          color: FAMILY_COLORS[r.family] || SERIES_COLORS[0],
          tipTitle: `${r.cpu_model} (${r.os} · ${r.arch})`,
          tipRows: [
            ["Best 31K Lookup", `${fmtNum(r.best_ns, 3)} ns/key (${fmtNum(r.best_gkeys_s, 2)} Gkeys/s)`],
            ["Winning Tier", `${r.best_tier} · ${r.best_hash}`],
            ["Compiler", r.winning_compiler || "\u2014"],
            ["RawDog JIT Warm", r.jit_warm_us != null ? `${fmtNum(r.jit_warm_us, 1)} \u00b5s (${fmtNum(r.jit_best_ns, 3)} ns)` : "\u2014"],
            ["Peak HashKeys", r.hk_best_gkeys_s != null ? `${fmtNum(r.hk_best_gkeys_s, 2)} Gkeys/s (${r.hk_best_isa})` : "\u2014"],
            ["CompactPilot 31K", r.pilot_31k_ns != null ? `${fmtNum(r.pilot_31k_ns, 3)} ns/key` : "\u2014"],
            ...(r.memory_summary ? [["Memory", r.memory_summary]] : []),
          ],
        }));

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
          render: (r) =>
            `<strong>${esc(r.cpu_model)}</strong><span class="phb-cell-sub">${esc(r.os)} · ${esc(r.arch)}${r.microarchitecture ? " · " + esc(r.microarchitecture) : ""}</span>`,
        },
        {
          key: "family",
          label: "Family",
          render: (r) => `<span class="phb-tag phb-tag-arch">${esc(r.family)}</span>`,
        },
        { key: "best_ns", label: "Best ns/key", num: true, heat: "lower", digits: 3 },
        { key: "best_gkeys_s", label: "Gkeys/s", num: true, heat: "higher", digits: 2 },
        {
          key: "best_tier",
          label: "Winning Hash · Tier",
          render: (r) =>
            `<code>${esc(r.best_hash)}</code><span class="phb-cell-sub">${esc(r.best_tier)}${r.winning_compiler ? " · " + esc(r.winning_compiler) : ""}</span>`,
        },
        { key: "jit_best_ns", label: "Online JIT ns", num: true, heat: "lower", digits: 3 },
        { key: "jit_warm_us", label: "JIT \u00b5s", num: true, heat: "lower", digits: 1 },
        { key: "hk_best_gkeys_s", label: "HashKeys Gk/s", num: true, heat: "higher", digits: 2 },
        { key: "pilot_31k_ns", label: "Pilot 31K ns", num: true, heat: "lower", digits: 3 },
      ];

      const hashCols = [
        {
          key: "cpu_model",
          label: "CPU / Platform",
          render: (r) => `<strong>${esc(r.cpu_model)}</strong><span class="phb-cell-sub">${esc(r.os)} · ${esc(r.arch)}</span>`,
        },
        { key: "best_ns", label: "Overall Best", num: true, heat: "lower", digits: 3 },
        ...CURATED_HASHES.map((h) => ({
          key: `h_${h.key}`,
          label: `${h.short} (ns)`,
          num: true,
          heat: "lower",
          digits: 3,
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
              <p class="phb-card-sub">Single-threaded, 100% output-verified 128 KiB L1/L2-resident lookup &amp; ALU benchmarks primed from <code>tpn/perfecthash-benchmarks</code> (${data.meta.platform_count} platform/OS profiles, ${data.meta.run_count} longitudinal runs).</p>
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
            ${Object.entries(FAMILY_COLORS)
              .filter(([k]) => k !== "x86-64")
              .map(
                ([k, c]) =>
                  `<span class="phb-legend-item"><span class="phb-legend-swatch" style="background:${c}"></span>${esc(k)}</span>`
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
              <h3 class="phb-card-title">Hardware Leaderboard (Click Any Column to Sort · Heat-Mapped)</h3>
              <p class="phb-card-sub">Emerald = fastest in column; rose = slowest. Switch to the 6-Hash Matrix to inspect all six curated hash functions per CPU.</p>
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
        .map((p) => ({
          x: p.compile_us,
          y: p.ns_per_key,
          color: engineColors[p.engine] || SERIES_COLORS[0],
          highlight: p.engine === "RawDog JIT" && p.ns_per_key < 0.55,
          tipTitle: `${p.cpu_model} · ${p.engine}`,
          tipRows: [
            ["Compile Time", `${fmtNum(p.compile_us, 1)} \u00b5s`],
            ["Lookup Latency", `${fmtNum(p.ns_per_key, 3)} ns/key`],
            ["Hash / ISA", `${p.hash} · ${p.isa || "native"}`],
            ["Tier", p.tier],
          ],
        }));

      // Scale ladder selector
      const scalePlatforms = Array.from(new Set(data.scalar_jit.scale_ladder.map((r) => r.platform_label)));
      if (!scalePlatforms.includes(state.scaleCpu) && scalePlatforms.length) {
        state.scaleCpu = scalePlatforms[0];
      }
      const scaleFiltered = data.scalar_jit.scale_ladder.filter((r) => r.platform_label === state.scaleCpu);
      const scaleModes = ["Chm01 AOT Native", "Chm01 RawDog JIT", "CompactPilot"];
      const scaleSeries = scaleModes.map((mode, idx) => ({
        label: mode,
        color: SERIES_COLORS[idx],
        points: scaleFiltered
          .filter((r) => r.mode === mode)
          .map((r) => ({
            x: r.n_keys,
            y: r.ns_per_key,
            extraTip: [["Tier", `${r.tier} (${r.hash})`]],
          })),
      }));

      const tierCols = [
        {
          key: "cpu_model",
          label: "CPU / Platform",
          render: (r) => `<strong>${esc(r.cpu_model)}</strong><span class="phb-cell-sub">${esc(r.os)} · ${esc(r.arch)}</span>`,
        },
        { key: "aot_native_scalar_ns", label: "AOT Native Scalar", num: true, heat: "lower", digits: 3 },
        { key: "aot_native_batch_ns", label: "AOT Native Batch", num: true, heat: "lower", digits: 3 },
        { key: "rawdog_scalar_ns", label: "RawDog Scalar", num: true, heat: "lower", digits: 3 },
        { key: "rawdog_simd_ns", label: "RawDog SIMD", num: true, heat: "lower", digits: 3 },
        { key: "rawdog_warm_us", label: "RawDog \u00b5s", num: true, heat: "lower", digits: 1 },
        { key: "llvm_batch_ns", label: "LLVM MCJIT", num: true, heat: "lower", digits: 3 },
        { key: "llvm_warm_us", label: "LLVM \u00b5s", num: true, heat: "lower", digits: 0 },
        { key: "c_portable_ns", label: "C Portable", num: true, heat: "lower", digits: 3 },
        { key: "pilot_31k_ns", label: "Pilot 31K", num: true, heat: "lower", digits: 3 },
      ];

      return `
        <div class="phb-section-intro">
          <div>
            <h2>Scalar Lookup Latency &amp; Microsecond Online JIT</h2>
            <p>Comparing ahead-of-time C++17/C11 tables against dependency-free <code>RawDog</code> machine-code emission (<code>15–58 &micro;s</code> warm) and LLVM MCJIT across all 20 CPU profiles and key scales from 31K (L1/L2) through 10M (L3/DRAM).</p>
          </div>
        </div>

        <div class="phb-grid-2">
          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">Compile Time vs. Lookup Latency Pareto (Log-X)</h3>
                <p class="phb-card-sub">Bottom-left is optimal. <code>RawDog</code> hits AOT-class lookup speed (<code>0.42–0.68 ns/key</code>) while compiling 24&times;–154&times; faster than LLVM and 4,000&times;+ faster than <code>cc</code>.</p>
              </div>
            </div>
            ${renderScatterChart(paretoPts, {
              logX: true,
              xLabel: "Compilation Time (\u00b5s, log scale) — lower is better",
              yLabel: "Lookup Latency (ns/key)",
              xFmt: (v) => (v >= 1e6 ? `${v / 1e6}s` : v >= 1e3 ? `${v / 1e3}ms` : `${v}\u00b5s`),
              yDigits: 2,
              legend: Object.entries(engineColors).map(([label, color]) => ({ label, color })),
              ariaLabel: "Compile time versus lookup latency scatter plot",
            })}
          </div>

          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">Cache-Tier Scale Ladder (31K &rarr; 10M Keys)</h3>
                <p class="phb-card-sub">Watch <code>Chm01</code> (~33–67 bpk) vs. <code>CompactPilot</code> (~2.68 bpk) as tables grow across L1d, L2, L3, and DRAM.</p>
              </div>
              <select class="phb-select" data-scale-cpu aria-label="Select CPU platform">
                ${scalePlatforms
                  .map((p) => `<option value="${esc(p)}" ${p === state.scaleCpu ? "selected" : ""}>${esc(p)}</option>`)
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
              ariaLabel: "Lookup latency versus key count",
            })}
          </div>
        </div>

        <div class="phb-card">
          <div class="phb-card-hdr">
            <div>
              <h3 class="phb-card-title">Execution Tier Breakdown Across Platforms (31,016 Keys · ns/key &amp; JIT &micro;s)</h3>
              <p class="phb-card-sub">All lookup values in <code>ns/key</code> (lower is better); JIT columns report warm code-generation latency in microseconds.</p>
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
      const hkItems = data.simd_vector.hashkeys.map((r) => ({
        label: `${r.cpu_model} (${r.best_isa})`,
        value: r.best_gkeys_s,
        valueLabel: `${fmtNum(r.best_gkeys_s, 2)} Gk/s`,
        color: FAMILY_COLORS[r.family] || SERIES_COLORS[1],
        tipTitle: `${r.cpu_model} · ${r.best_isa}`,
        tipRows: [
          ["Peak HashKeys", `${fmtNum(r.best_gkeys_s, 2)} Gkeys/s (${fmtNum(r.best_ns, 4)} ns/key)`],
          ["Winning Hash", r.best_hash],
          ["Scalar Baseline", r.scalar_ns != null ? `${fmtNum(r.scalar_ns, 4)} ns/key` : "\u2014"],
          ["SIMD Speedup", r.simd_speedup_x != null ? `${fmtNum(r.simd_speedup_x, 2)}x vs scalar` : "\u2014"],
        ],
      }));

      // Top 8 platforms for RawDog SIMD width grouped bar chart
      const widthTop = data.simd_vector.width_scaling.slice(0, 8).map((r) => ({
        label: r.cpu_model.replace(/AMD |Intel |NVIDIA |Apple |ARM /g, ""),
        fullLabel: `${r.cpu_model} (${r.os})`,
        subLabel: r.arch,
        values: {
          x1: r.rawdog_x1_ns,
          x4: r.rawdog_x4_ns,
          x8: r.rawdog_x8_ns,
          x16: r.rawdog_x16_ns,
        },
        extraTip: [
          ["AOT Native Scalar", r.aot_scalar_ns != null ? `${fmtNum(r.aot_scalar_ns, 3)} ns/key` : "\u2014"],
        ],
      }));

      const hkCols = [
        {
          key: "cpu_model",
          label: "CPU / Platform",
          render: (r) => `<strong>${esc(r.cpu_model)}</strong><span class="phb-cell-sub">${esc(r.os)} · ${esc(r.best_isa)}</span>`,
        },
        { key: "best_gkeys_s", label: "Peak Gkeys/s", num: true, heat: "higher", digits: 2 },
        { key: "best_ns", label: "Best ns/key", num: true, heat: "lower", digits: 4 },
        { key: "scalar_ns", label: "Scalar ns", num: true, heat: "lower", digits: 4 },
        {
          key: "simd_speedup_x",
          label: "SIMD Gain",
          num: true,
          heat: "higher",
          fmt: (v) => `${fmtNum(v, 2)}x`,
        },
        ...CURATED_HASHES.map((h) => ({
          key: `hk_${h.key}`,
          label: `${h.short} ns`,
          num: true,
          heat: "lower",
          digits: 4,
          getValue: (r) => (r.per_hash_best_isa_ns || {})[h.key],
        })),
      ];

      const widthCols = [
        {
          key: "cpu_model",
          label: "CPU / Platform",
          render: (r) => `<strong>${esc(r.cpu_model)}</strong><span class="phb-cell-sub">${esc(r.os)} · ${esc(r.arch)}</span>`,
        },
        { key: "aot_scalar_ns", label: "AOT Scalar ns", num: true, heat: "lower", digits: 3 },
        { key: "rawdog_x1_ns", label: "RawDog x1 ns", num: true, heat: "lower", digits: 3 },
        { key: "rawdog_x4_ns", label: "RawDog x4 (NEON/128)", num: true, heat: "lower", digits: 3 },
        { key: "rawdog_x8_ns", label: "RawDog x8 (AVX2)", num: true, heat: "lower", digits: 3 },
        { key: "rawdog_x16_ns", label: "RawDog x16 (AVX-512)", num: true, heat: "lower", digits: 3 },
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
                <p class="phb-card-sub">Pure SIMD hashing pipeline without table gathers (higher is better).</p>
              </div>
            </div>
            ${renderHorizontalBarChart(hkItems, {
              xLabel: "Throughput (Gkeys/s, higher is better)",
              digits: 1,
              rowH: 25,
              padL: 245,
              ariaLabel: "HashKeys SIMD throughput chart",
            })}
          </div>

          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title"><code>RawDog_SIMD</code> Lookup Latency by Vector Width (Top 8 CPUs)</h3>
                <p class="phb-card-sub">End-to-end table lookup (<code>ns/key</code>, lower is better). Notice why wide AVX-512 gathers can trail AVX2/NEON on specific uArches.</p>
              </div>
            </div>
            ${renderGroupedBarChart(
              widthTop,
              [
                { key: "x1", label: "RawDog x1 (Scalar)", color: SERIES_COLORS[6] },
                { key: "x4", label: "RawDog x4 (128-bit/NEON)", color: SERIES_COLORS[2] },
                { key: "x8", label: "RawDog x8 (AVX2)", color: SERIES_COLORS[1] },
                { key: "x16", label: "RawDog x16 (AVX-512)", color: SERIES_COLORS[0] },
              ],
              { yLabel: "Latency (ns/key, lower is better)", unit: "ns/key", digits: 3, height: 360 }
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
              <h3 class="phb-card-title">Full 20-Platform SIMD Lookup Width Table (ns/key)</h3>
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
    function renderSolving() {
      const cpRows = data.solving.compact_pilot_cpu_scaling.filter(
        (r) => r.keys === state.solvingKeys
      );
      const cpus = Array.from(new Set(cpRows.map((r) => r.cpu)));
      const cpSeries = cpus.map((cpu, idx) => ({
        label: cpu,
        color: SERIES_COLORS[idx % SERIES_COLORS.length],
        points: cpRows
          .filter((r) => r.cpu === cpu)
          .map((r) => ({
            x: r.threads,
            y: state.solvingMetric === "mkeys_per_s" ? r.mkeys_per_s : r.speedup_vs_1t_x,
            extraTip: [
              ["Solve Time", `${fmtNum(r.solve_ms, 1)} ms`],
              ["Shards", String(r.shards)],
              ["Speedup vs 1T", `${fmtNum(r.speedup_vs_1t_x, 2)}x`],
            ],
          })),
      }));

      // B300 Multi-GPU Chm02
      const b300 = data.solving.b300_multigpu_chm02 || [];
      const b300Series = [
        {
          label: "Warm Search (s)",
          color: SERIES_COLORS[1],
          points: b300.map((r) => ({
            x: r.gpus,
            y: r.warm_search_s,
            extraTip: [["Warm Speedup", `${fmtNum(r.warm_speedup_x, 2)}x`]],
          })),
        },
        {
          label: "Warm Creation (s)",
          color: SERIES_COLORS[0],
          points: b300.map((r) => ({ x: r.gpus, y: r.warm_creation_s })),
        },
        {
          label: "Cold Wall Time (s, includes host init)",
          color: SERIES_COLORS[4],
          dashed: true,
          points: b300.map((r) => ({ x: r.gpus, y: r.cold_wall_s })),
        },
      ];

      // GraphImpl2 vs GraphImpl3 grouped bars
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
            fullLabel: `${Number(nStr).toLocaleString()} keys · ${tStr} thread(s)`,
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
            <h2>Table Solving &amp; Construction Scaling (CPU Multi-Core, <code>GraphImpl3</code> &amp; 8-GPU Blackwell)</h2>
            <p>Construction throughput across multi-core x86-64/ARM64 servers (<code>CompactPilot</code> sharded solver), packed XOR peeling (<code>GraphImpl3</code> vs. legacy <code>GraphImpl2</code>), and 8&times; B300 multi-GPU <code>Chm02</code> search.</p>
          </div>
          <a class="phb-pill-badge" href="${esc(data.meta.paper1_companion_url)}" target="_blank" rel="noopener">Open Full Paper 1 CPU Companion &nearr;</a>
        </div>

        <div class="phb-card">
          <div class="phb-card-hdr">
            <div>
              <h3 class="phb-card-title"><code>CompactPilot</code> Multi-Core CPU Construction Scaling</h3>
              <p class="phb-card-sub">Sharded parallel pilot search across 1M, 10M, and 50M 64-bit keys on six CPU architectures (Paper 1 companion dataset).</p>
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
            height: 330,
          })}
        </div>

        <div class="phb-grid-2">
          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">8&times; B300 Multi-GPU <code>Chm02</code> Search Scaling (2.41M Attempts)</h3>
                <p class="phb-card-sub">Warm search scales <strong>7.65&times;</strong> on 8 GPUs (<code>3.97s &rarr; 0.52s</code>). Candid note: cold wall time rises at 8 GPUs due to multi-device CUDA init overhead.</p>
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
              <p class="phb-card-sub">All ${seeds.length} independent seeds solved with <strong>${(data.solving.seed_determinism || {}).retries || 0} retries</strong> in <code>${fmtNum(seedMin, 1)}–${fmtNum(seedMax, 1)} ms</code> (hover individual runs for max eviction chain depth).</p>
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
            { xLabel: "Build Time (ms)", digits: 0, rowH: 23, padL: 195 }
          )}
        </div>
      `;
    }

    // ------------------------------------------------------------------------
    // Tab 5: GPU (CUDA, SMEM & cuco)
    // ------------------------------------------------------------------------
    function renderGpu() {
      const fleetFiltered = data.gpu.pilot_fleet
        .filter((r) => r.n_keys === state.gpuFleetKeys)
        .filter((r) => r[state.gpuFleetMetric] != null)
        .slice()
        .sort((a, b) => b[state.gpuFleetMetric] - a[state.gpuFleetMetric]);

      const fleetUnit = state.gpuFleetMetric === "build_mkeys_s" ? "Mkeys/s" : "Gprobes/s";
      const fleetItems = fleetFiltered.map((r, i) => ({
        label: r.gpu,
        value: Number(r[state.gpuFleetMetric]),
        valueLabel: `${fmtNum(r[state.gpuFleetMetric], state.gpuFleetMetric === "build_mkeys_s" ? 0 : 1)} ${fleetUnit}`,
        color: i < 2 ? "var(--phb-series-2)" : "var(--phb-series-1)",
        tipTitle: `NVIDIA ${r.gpu} (${fmtKeys(r.n_keys)} 64-bit keys)`,
        tipRows: [
          ["Peak Construction", r.build_mkeys_s != null ? `${fmtNum(r.build_mkeys_s, 1)} Mkeys/s` : "\u2014"],
          ["Resident Lookup", r.probe_gprobes_s != null ? `${fmtNum(r.probe_gprobes_s, 2)} Gprobes/s` : "\u2014"],
        ],
      }));

      // GB300 Join Footprint vs Throughput Scatter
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
          series: p.series,
          color: gbSeriesColors[p.series] || SERIES_COLORS[0],
          highlight: p.series.startsWith("Pilot"),
          annotate: p.label,
          annotateDx: off.dx,
          annotateDy: off.dy,
          annotateAnchor: off.anchor,
          tipTitle: `${p.series} · ${p.label}`,
          tipRows: [
            ["Logical Footprint", `${fmtNum(p.footprint_mb, 1)} MB`],
            ["Join Throughput", `${fmtNum(p.gprobes_s, 2)} Gprobes/s`],
          ],
        };
      });

      // RTX 5080 K* crossover curves
      const kstarSeries = (data.gpu.rtx5080_kstar_curves || []).map((c, idx) => ({
        label: c.series,
        color: idx === 0 ? "var(--phb-series-2)" : idx === 1 ? "var(--phb-series-4)" : SERIES_COLORS[(idx + 1) % SERIES_COLORS.length],
        dashed: idx > 0,
        points: c.points.map((pt) => ({ x: pt.k, y: pt.ms })),
      }));

      // RTX 5080 Checked lookup scatter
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
          color: chkColors[p.system] || SERIES_COLORS[0],
          highlight: p.system === "Pilot device_view",
          tipTitle: `${p.system} (${p.variant})`,
          tipRows: [
            ["Setup / Prep", `${fmtNum(p.setup_ms, 2)} ms`],
            ["Checked Probe Rate", `${fmtNum(p.gprobes_s, 2)} Gprobes/s`],
          ],
        }));

      const gpuCols = [
        { key: "gpu", label: "NVIDIA GPU" },
        { key: "n_keys", label: "Keys (64-bit)", num: true, fmt: fmtKeys },
        { key: "build_mkeys_s", label: "Peak Build (Mkeys/s)", num: true, heat: "higher", digits: 1 },
        { key: "build_fixed_mkeys_s", label: "Fixed Trials (Mkeys/s)", num: true, heat: "higher", digits: 1 },
        { key: "probe_gprobes_s", label: "Resident Lookup (Gprobes/s)", num: true, heat: "higher", digits: 2 },
      ];

      const drvGroups = (data.gpu.driver_latency || []).map((d) => ({
        label: d.device,
        values: {
          cold: d.cold_ptx_ms,
          repeat: d.repeat_ptx_ms,
          cubin: d.cubin_ms,
        },
      }));

      return `
        <div class="phb-section-intro">
          <div>
            <h2>CUDA GPU Construction, Shared-Memory Probes &amp; <code>cuco::static_map</code> Crossovers</h2>
            <p>Device-native <code>CompactPilot</code> (~2.68 bpk) across 8 NVIDIA GPU generations (Volta V100 through Blackwell B300/GB300), hitting <strong>1,016 Mkeys/s</strong> build and <strong>219.8 Gprobes/s</strong> resident lookup, alongside candid break-even <code>K*</code> curves against <code>cuco::static_map</code>.</p>
          </div>
          <a class="phb-pill-badge" href="${esc(data.meta.paper2_companion_url)}" target="_blank" rel="noopener">Open Full Paper 2 GPU Companion &nearr;</a>
        </div>

        <div class="phb-grid-2">
          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">8-GPU <code>PilotMphfCuda</code> Fleet</h3>
                <p class="phb-card-sub">Zero-copy device-input 64-bit construction &amp; resident lookup throughput.</p>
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
                  <button type="button" class="phb-pill ${state.gpuFleetMetric === "build_mkeys_s" ? "is-active" : ""}" data-gpu-metric="build_mkeys_s">Build</button>
                  <button type="button" class="phb-pill ${state.gpuFleetMetric === "probe_gprobes_s" ? "is-active" : ""}" data-gpu-metric="probe_gprobes_s">Lookup</button>
                </div>
              </div>
            </div>
            ${renderHorizontalBarChart(fleetItems, {
              xLabel: `${state.gpuFleetMetric === "build_mkeys_s" ? "Construction Throughput" : "Resident Probe Rate"} (${fleetUnit}, higher is better)`,
              digits: 0,
              padL: 145,
              rowH: 30,
            })}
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

        <div class="phb-grid-2">
          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">RTX 5080 Break-Even <code>K*</code> Pass Curves (Candid Crossover)</h3>
                <p class="phb-card-sub"><strong>Where <code>cuco</code> wins:</strong> for <code>K &lt; 51–116</code> passes on dynamic builds, <code>cuco</code>'s near-zero setup wins. Above <code>K*</code>, Packed Pilot's lower per-pass cost pulls ahead permanently.</p>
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
                <p class="phb-card-sub"><code>Pilot device_view</code> hits <strong>98.8–99.9 Gprobes/s</strong> checked vs. <code>2.6–22.4 Gprobes/s</code> for <code>cuco</code>; RawDog PTX emits in <code>0.148 ms</code> vs. NVRTC <code>31.5 ms</code>.</p>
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

        <div class="phb-grid-2">
          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">GPU Fleet Table (All Key Sizes)</h3>
                <p class="phb-card-sub">Sortable heat-mapped measurements from Paper 2.</p>
              </div>
            </div>
            ${renderSortableTable("gpu_fleet", data.gpu.pilot_fleet, gpuCols, state.sorts)}
          </div>

          <div class="phb-card">
            <div class="phb-card-hdr">
              <div>
                <h3 class="phb-card-title">CUDA Driver Load Latency (Cold PTX vs. Cached PTX vs. Cubin)</h3>
                <p class="phb-card-sub">Repeat PTX caching cuts kernel load latency from <code>11–36.5 ms</code> down to <code>0.09–0.25 ms</code>.</p>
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
      const machineObj = machines.find((m) => m.id === state.sotaMachine);
      const rows = machineObj
        ? catRows.filter((r) => r.hardware === machineObj.label || r.hardware === machineObj.full_label)
        : catRows;

      // Space (bpk) vs Batch Latency Scatter
      const speedCol = cat.columns.find((c) => c.key === "batch_ns") || cat.columns.find((c) => c.key === "build_mkeys_s");
      const scatterPts = rows
        .filter((r) => r.bpk != null && speedCol && r[speedCol.key] != null)
        .map((r) => {
          const cleanName = r.system_html.replace(/<[^>]+>/g, "");
          return {
            x: Number(r.bpk),
            y: Number(r[speedCol.key]),
            color: r.is_perfecthash ? "var(--phb-series-2)" : "var(--phb-series-4)",
            highlight: Boolean(r.is_perfecthash),
            annotate: r.is_perfecthash ? `${cleanName.replace("PerfectHash ", "")} (${r.hardware})` : "",
            tipTitle: `${cleanName} · ${r.hardware}`,
            tipRows: [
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
          getValue: (r) => r.system_html.replace(/<[^>]+>/g, ""),
          render: (r) =>
            `${r.system_html}${r.is_perfecthash ? ' <span class="phb-tag phb-tag-arch">PerfectHash</span>' : ""}`,
        },
        { key: "hardware", label: "Hardware" },
        ...(cat.columns || []).map((c) => ({
          key: c.key,
          label: `${c.label} (${c.unit})`,
          num: true,
          heat: c.better,
          digits: c.decimals == null ? 2 : c.decimals,
        })),
        {
          key: "notes_html",
          label: "Engineering Notes",
          sortable: false,
          render: (r) => `<span style="font-size:0.79rem;color:var(--phb-muted)">${r.notes_html || ""}</span>`,
        },
      ];

      return `
        <div class="phb-section-intro">
          <div>
            <h2>Head-to-Head SOTA Comparisons &amp; Candid Engineering Boundaries</h2>
            <p>Synced from the same canonical dataset as the <a href="../research/#sota-cross-hardware-matrix">Research Hub</a>. Compare PerfectHash directly against <code>PtrHash</code>, <code>sux-rs</code> (<code>PHunc</code>, <code>VFunc</code>, <code>MWHC</code>, <code>PHastR</code>), <code>PTHash</code>, <code>nbperf</code>, <code>CMPH</code>, <code>absl::flat_hash_map</code>, <code>Binary Fuse8</code>, <code>cuco</code>, and <code>PHOBIC-GPU</code>—including every regime where competitors win.</p>
          </div>
          <a class="phb-pill-badge" href="../research/#section-boundaries">View Citations &amp; PDFs in Research Hub &rarr;</a>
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
            <div class="phb-pill-group">
              <button type="button" class="phb-pill ${state.sotaMachine === "all" ? "is-active" : ""}" data-sota-machine="all">All Hardware</button>
              ${machines
                .map(
                  (m) =>
                    `<button type="button" class="phb-pill ${state.sotaMachine === m.id ? "is-active" : ""}" data-sota-machine="${esc(m.id)}">${esc(m.label)}</button>`
                )
                .join("")}
            </div>
          </div>

          <h3 class="phb-card-title">${esc(cat.title)}</h3>
          <p class="phb-card-sub" style="margin-bottom:0.7rem">${cat.takeaway_html}</p>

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
            scatterPts.length >= 2
              ? `<div style="margin-bottom:1rem">${renderScatterChart(scatterPts, {
                  xLabel: "Index Space Footprint (bits/key, lower is smaller)",
                  yLabel: `${speedCol.label} (${speedCol.unit}, ${speedCol.better === "lower" ? "lower is faster" : "higher is faster"})`,
                  xDigits: 1,
                  yDigits: speedCol.decimals == null ? 1 : speedCol.decimals,
                  height: 270,
                  legend: [
                    { label: "PerfectHash", color: "var(--phb-series-2)" },
                    { label: "External SOTA Competitor", color: "var(--phb-series-4)" },
                  ],
                })}</div>`
              : ""
          }

          ${renderSortableTable("sota", rows, sotaCols, state.sorts)}
        </div>

        <div class="phb-callout-candid">
          <strong>Candid Engineering Boundaries — Where Other SOTA Structures Beat PerfectHash:</strong>
          Perfect hashing trades upfront static build work for branch-free <em>O</em>(1) lookups. The seven regimes below document exactly where another data structure is the stronger engineering choice—with zero spin.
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
            <p>Every major workload in <code>examples/</code> benchmarked against its real production alternative—explicitly calling out <strong>wins</strong>, <strong>regime crossovers</strong> (<code>K*</code>, hit rate, cold vs. resident), and <strong>areas where competitors remain the better choice</strong>.</p>
          </div>
          <a class="phb-pill-badge" href="../advisor.html">Launch Interactive Advisor &rarr;</a>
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
                    <div class="phb-uc-domain">${esc(u.domain)} · <code>${esc(u.example_dir)}</code></div>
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
                  <a href="${esc(u.guide_href)}">Read Guide &amp; Code &rarr;</a>
                  ${u.advisor_preset ? `<a href="../advisor.html?preset=${encodeURIComponent(u.advisor_preset)}">Open in Advisor &rarr;</a>` : ""}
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
    // Master Render & Event Delegation
    // ------------------------------------------------------------------------
    function render() {
      let panelHtml = "";
      if (state.tab === "overview") panelHtml = renderOverview();
      else if (state.tab === "scalar") panelHtml = renderScalar();
      else if (state.tab === "simd") panelHtml = renderSimd();
      else if (state.tab === "solving") panelHtml = renderSolving();
      else if (state.tab === "gpu") panelHtml = renderGpu();
      else if (state.tab === "sota") panelHtml = renderSota();
      else if (state.tab === "usecases") panelHtml = renderUseCases();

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
              <a class="phb-subnav-ext" href="${esc(data.meta.benchmarks_repo_url)}" target="_blank" rel="noopener" title="perfecthash-benchmarks @ ${esc(data.meta.benchmarks_repo_short_commit)}">Benchmarks Repo &nearr;</a>
              <a class="phb-subnav-ext" href="data.json">JSON</a>
            </div>
          </div>
        </nav>

        <div class="phb-main">
          <header class="phb-hero">
            <div>
              <div class="phb-eyebrow">Empirical Performance &amp; SOTA Comparisons</div>
              <h1>PerfectHash Benchmarks</h1>
              <p class="phb-hero-sub">Reproducible, output-verified measurements across <strong>${data.meta.platform_count} CPU platforms</strong>, <strong>${data.meta.gpu_count} NVIDIA GPUs</strong>, <strong>${data.meta.sota_rows} head-to-head SOTA entries</strong>, and <strong>${data.meta.usecase_count} production use cases</strong>—highlighting both Speed-of-Light wins and candid regimes where other data structures win.</p>
            </div>
            <div class="phb-provenance-pills">
              <a class="phb-pill-badge" href="${esc(data.meta.paper1_companion_url)}" target="_blank" rel="noopener">Paper 1 CPU Companion &nearr;</a>
              <a class="phb-pill-badge" href="${esc(data.meta.paper2_companion_url)}" target="_blank" rel="noopener">Paper 2 GPU Companion &nearr;</a>
              <a class="phb-pill-badge" href="../when-to-use.html">When &amp; When Not to Use &rarr;</a>
            </div>
          </header>

          <section role="tabpanel">${panelHtml}</section>
        </div>
      `;

      bindEvents();
      bindChartTooltips(container);
    }

    function bindEvents() {
      container.querySelectorAll("[data-tab]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.tab = btn.getAttribute("data-tab");
          updateHash();
      render();
          window.scrollTo({ top: 0, behavior: "smooth" });
        });
      });

      container.querySelectorAll("[data-jump-tab]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const target = btn.getAttribute("data-jump-tab");
          if (target && target !== state.tab) {
            state.tab = target;
            updateHash();
        render();
            window.scrollTo({ top: 0, behavior: "smooth" });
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
          state.sotaCategory = btn.getAttribute("data-sota-cat");
          state.sotaMachine = "all";
      render();
        });
      });

      container.querySelectorAll("[data-sota-machine]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.sotaMachine = btn.getAttribute("data-sota-machine");
      render();
        });
      });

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

      // Sortable table headers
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

    // Re-render heat-map intensities when Quarto dark/light theme toggles
    const obs = new MutationObserver(() => render());
    obs.observe(document.body, { attributes: true, attributeFilter: ["class"] });
    window.addEventListener("hashchange", () => {
      syncFromHash();
  render();
    });

    // Keep sticky sub-navbar flush beneath the rendered Quarto top navbar
    function syncTopNavHeight() {
      const nav = document.querySelector("#quarto-header .navbar");
      if (nav) {
        const h = Math.round(nav.getBoundingClientRect().height);
        if (h > 30) container.style.setProperty("--phb-top-nav-h", `${h}px`);
      }
    }
    syncTopNavHeight();
    window.addEventListener("resize", syncTopNavHeight);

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
