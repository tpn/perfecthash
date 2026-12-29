// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { CAPACITY, Waterfall, palettes } from "./webgl_waterfall.js";

const $ = selector => document.querySelector(selector);
const set = (element, value) => {
  if (element.textContent !== value) element.textContent = value;
};
const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const signed = n => (n > 0 ? "+" : "") + n.toFixed(1);
const ms = ns => (ns / 1e6).toFixed(1) + " ms";
const rate = m => m.duration_ns ? m.total_events * 1e9 / m.duration_ns : 0;
const clamp = (n, low, high) => Math.max(low, Math.min(n, high));
const peak = columns => columns.reduce((a, b) =>
  !a || a.meta.top_spike_delta < b.meta.top_spike_delta ? b : a, null);
const notice = error => set($("#notice"), error.message ?? String(error));
const panes = [];
let mode, rows, labels, labelsByMode, origin = 0, end = 0, view, hover, selection, drag;
let paused = false, dirty = true, socket, retry, generation = 0;
let capabilities, capture, sessionId, rateSample, statusRevision = 0;
const invalidate = () => { dirty = true; };
const symbolMode = () => $("#symbols")?.value || "qualified";
const rowLabel = row => (labelsByMode?.[symbolMode()] ?? labels)?.[row];

function formatSymbol(item) {
  const current = symbolMode();
  if (current === "qualified") return item.qualified_symbol || item.symbol;
  if (current === "signature") return item.signature_symbol || item.symbol;
  return item.symbol;
}

function symbolTitle(item, shown) {
  const details = [];
  if (item.signature_symbol && item.signature_symbol !== shown) details.push(item.signature_symbol);
  if (item.symbol && item.symbol !== shown && item.symbol !== item.signature_symbol) details.push(item.symbol);
  return details.join("\n");
}

async function request(url, options = {}) {
  // A paused or reconnecting viewer can miss a reset. Keep reads, exports
  // and commands tied to the same session as the displayed waterfall.
  if (sessionId != null) {
    options.headers = {...options.headers, "X-Scope-Session": String(sessionId)};
  }
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw Error(body?.error || `${url} · HTTP ${response.status}`);
  }
  return response;
}

async function api(url, body) {
  const response = await request(url, body && {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  });
  return response.json();
}

// The JSON prefix need not end on a four-byte boundary.
function unpack(buffer, offset = 0) {
  const size = new DataView(buffer).getUint32(offset, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, offset + 4, size)));
  const data = new Float32Array(buffer.slice(offset + 4 + size));
  return {meta, data};
}

function column(idx, meta, counts) {
  return {idx, meta, counts, boundary: idx > 0 && meta.active_functions > 0 && meta.adjacent_cosine < .5};
}

function upload(pane, index, c) {
  c.maximum = Math.max(...c.counts);
  pane.renderer.put(index, c.counts, c.boundary);
}

function compare(report) {
  const {before: a, after: b} = report;
  const pages = s => s.mean_active_pages_4k.toFixed(1);
  const ratio = s => s.mean_scatter_ratio.toFixed(2) + "×";
  $("#comparison").hidden = false;
  set($("#duration"), signed(report.duration_delta_ns / 1e6) + " ms");
  set($("#duration-pair"), ms(a.duration_ns) + " → " + ms(b.duration_ns));
  set($("#pages"), signed(b.mean_active_pages_4k - a.mean_active_pages_4k));
  set($("#pages-pair"), pages(a) + " → " + pages(b));
  set($("#ratio"), ratio(a) + " → " + ratio(b));
  set($("#ratio-pair"), `p95 ${a.p95_scatter_ratio.toFixed(2)}× → ${b.p95_scatter_ratio.toFixed(2)}×`);
}

async function load(id, hello) {
  const diff = mode === "diff";
  const params = new URLSearchParams({rows, grouping: $("#grouping").value});
  if (hello) {
    params.set("anchor", hello.anchor);
    params.set("start", Math.max(0, hello.total_epochs - CAPACITY));
  } else if (paused) {
    params.set("start", origin);
    params.set("end", end);
  }
  const response = await request("/api/" + (diff ? "diff" : "waterfall") + "?" + params);
  const buffer = await response.arrayBuffer();
  if (id !== generation) return;
  // A grouping change must still update the rows, but only for the
  // frozen range if Pause overtook this live snapshot.
  if (hello && paused) return load(id);
  const {meta, data} = unpack(buffer);
  labels = meta.row_labels;
  labelsByMode = meta.row_labels_by_mode || null;
  if (diff) compare(meta);
  origin = meta.start ?? 0;
  end = origin;
  let offset = 0;
  for (const p of panes) {
    const epochs = (diff ? meta[p.side] : meta).epochs;
    p.columns = epochs.map((m, i) => column(i + origin, m, data.subarray(offset, offset += rows)));
    if (hello && p.columns.length > CAPACITY) p.columns = p.columns.slice(-CAPACITY);
    origin = p.columns[0]?.idx ?? origin;
    p.bins = null;
    if (p.columns.length <= CAPACITY) for (const c of p.columns) upload(p, c.idx, c);
    end = Math.max(end, origin + p.columns.length);
  }
  if (!$("#target-dialog").open) notice("");
  if (!paused) view = null;
  invalidate();
  if (!selection || (!paused && (!hello || selection.idx < origin))) inspectPeak();
}

// Subscribe before the initial GET. Ignore the overlap and resync on gaps.
function connect() {
  let id = ++generation;
  clearTimeout(retry);
  socket?.close();
  // Controller sessions still need reset and status messages during replay.
  if (!capabilities && (mode !== "live" || paused)) {
    load(id).catch(notice);
    return;
  }
  let pending = [];
  let refreshAt = Infinity, awaitingActivity = false;
  const ws = socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws?grouping=${$("#grouping").value}`);
  ws.binaryType = "arraybuffer";
  function append(buffer) {
    const idx = new DataView(buffer).getUint32(1, true);
    if (idx < end) return;
    if (idx !== end) return ws.close();
    const p = panes[0], {meta, data} = unpack(buffer, 5);
    const c = column(idx, meta, data);
    p.columns.push(c);
    if (p.columns.length > CAPACITY) {
      p.columns.shift();
      origin++;
    }
    upload(p, idx, c);
    end++;
    if (idx === 0) inspect(p, idx);
    invalidate();
  }
  ws.onmessage = async ({data}) => {
    if (id !== generation) return;
    if (typeof data !== "string") {
      if (!pending && (paused || mode !== "live")) return;
      document.body.dataset.frames = String(+document.body.dataset.frames + 1);
      if (pending) return pending.push(data);
      append(data);
      if (end >= refreshAt || (awaitingActivity && panes[0].columns.at(-1)?.meta.total_events)) connect();
      return;
    }
    const control = JSON.parse(data);
    if (control.type === "capture_status") {
      // A stop may overtake the new target's initial live metadata.
      if (sessionId == null || (!control.status.active && pending)) return connect();
      return receiveStatus(control.status);
    }
    if (control.type === "reset") {
      id = ++generation;
      pending = [];
      refreshAt = Infinity;
      awaitingActivity = false;
      clearSession();
    } else if (control.type === "hello") {
      if (sessionId !== control.session_id) clearSession();
    } else return;
    const token = id;
    try {
      if (sessionId == null || control.mode !== mode) {
        // A reset may have happened while disconnected, or while loading a
        // previous snapshot. Never replay pending columns across sessions.
        const revision = ++statusRevision;
        const meta = await api("/api/meta");
        if (token !== generation) return;
        if (control.type === "hello" && control.session_id !== meta.session_id) return connect();
        // Only a newer status from this same session can supersede metadata.
        if (sessionId === meta.session_id && revision !== statusRevision) meta.capture_status = capture;
        applyMeta(meta);
      }
      await load(token, mode === "live" && !paused ? control : null);
      if (token !== generation) return;
      if (paused || mode !== "live") {
        pending = null;
        return;
      }
      for (const buffer of pending) append(buffer);
      pending = null;
      if ($("#grouping").value === "hot") {
        // Re-rank the entire visible history together. Updating only the newest
        // column would mix different function identities in the same row.
        refreshAt = control.anchor + 512;
        const first = panes[0].columns.find(c => c.meta.total_events);
        awaitingActivity = !first;
        if (end >= refreshAt || (first && first.idx >= control.anchor)) connect();
      }
    } catch (error) {
      if (token !== generation) return;
      notice(error);
      ws.close();
    }
  };
  ws.onclose = () => {
    if (id !== generation) return;
    notice("Stream interrupted · reconnecting…");
    retry = setTimeout(connect, 1000);
  };
}

function pause(value) {
  paused = value;
  set($("#pause"), paused ? "▶ Resume" : "Ⅱ Pause");
  set($("#mode"), paused ? "Paused" : mode);
  if (paused) {
    if (capabilities) return; // Ignore new columns but keep the controls live.
    generation++;
    clearTimeout(retry);
    socket?.close();
  } else connect();
}

function visible(p) {
  const [a, b] = view ?? [origin, end];
  return p.columns.slice(a - origin, b - origin);
}

function inspectPeak() {
  const p = selection?.pane ?? panes[0];
  const c = peak(visible(p));
  if (c) inspect(p, c.idx);
  else if (p === panes[0] && panes[1]?.columns.length) inspect(panes[1], peak(visible(panes[1])).idx);
}

let spikes = [], durations = [], showDurations = false;
const latency = ns => ns >= 1e6 ? (ns / 1e6).toFixed(2) + " ms" :
  ns >= 1e3 ? (ns / 1e3).toFixed(2) + " µs" : ns.toFixed(1) + " ns";

function renderInspector(durationView) {
  showDurations = durationView && durations.length > 0;
  $("#inspector-tabs").hidden = !durations.length;
  $("#show-durations").setAttribute("aria-pressed", showDurations);
  $("#show-spikes").setAttribute("aria-pressed", !showDurations);
  $("#duration-head").hidden = !showDurations;
  $("#count-head").hidden = showDurations;
  const list = $("#spikes");
  list.replaceChildren();
  for (const s of showDurations ? durations : spikes) {
    const li = document.createElement("li");
    const add = (tag, value) => {
      const node = document.createElement(tag);
      node.textContent = value;
      return li.appendChild(node);
    };
    const shown = formatSymbol(s) || s.entry_va;
    const tip = symbolTitle(s, shown);
    if (showDurations) {
      const title = add("strong", shown);
      title.className = "duration-symbol";
      if (tip) title.title = tip;
      add("span", `${latency(s.mean_ns)} / ${latency(s.max_ns)}`).className = "latency";
      add("b", (s.total_ns / 1e6).toFixed(3)).title = latency(s.total_ns);
      add("span", s.call_count.toLocaleString("en"));
      add("small", `${s.module} · VA ${s.entry_va} · Capture ranking`);
    } else {
      const title = add("strong", shown);
      if (tip) title.title = tip;
      add("span", `${s.count} / ${s.prior_ema.toFixed(1)}`);
      add("b", signed(s.delta)).className = "delta";
      const page = "0x" + (BigInt(s.entry_va) >> 12n).toString(16);
      add("small", `${s.module} · VA ${s.entry_va} · ${s.byte_size} B\nPage ${page} · ${s.pages_4k} × 4 KiB · ${s.sigma.toFixed(2)}σ`);
    }
    list.append(li);
  }
  if (selection && !list.children.length) set(list, "No active functions in this epoch.");
}

async function inspect(pane, idx) {
  const current = selection = {pane, idx};
  invalidate();
  const side = mode === "diff" ? pane.side.toUpperCase() + " · " : "";
  set($("#epoch"), `${side}Epoch ${idx}`);
  set($("#phase"), "");
  set($("#entropy"), "");
  spikes = [];
  if (!showDurations) $("#spikes").replaceChildren();
  try {
    const result = await api(`/api/epoch/${idx}/spikes?top=25&side=${pane.side}`);
    if (selection !== current) return;
    const {epoch} = result;
    set($("#phase"), "Phase " + epoch.phase_id);
    set($("#entropy"), `${ms(epoch.start_ns)} · ${epoch.entropy_bits.toFixed(2)} bits · ${epoch.total_events.toLocaleString("en")} events`);
    spikes = result.spikes;
    if (Array.isArray(result.top_durations)) durations = result.top_durations;
    renderInspector(showDurations);
  } catch (error) {
    if (selection === current) notice(error);
  }
}

// Preserve the strongest spike and per-row peaks in a long replay. Zooming
// recomputes from original columns, all the way down to individual epochs.
function prepare(p, left, length) {
  const step = Math.ceil(length / CAPACITY);
  if (end - origin <= CAPACITY) {
    p.bins = visible(p);
    p.start = left;
  } else if (p.left !== left || p.length !== length || !p.bins) {
    const raw = visible(p);
    p.bins = [];
    p.start = 0;
    for (let i = 0; i < raw.length; i += step) {
      const group = raw.slice(i, i + step);
      // Strip charts represent the hitch. Each waterfall row may instead
      // peak in another epoch, so keep its source for hover and inspection.
      const hitch = peak(group);
      const c = {...hitch, counts: new Float32Array(rows), sources: Array(rows).fill(hitch)};
      for (const col of group) {
        c.boundary ||= col.boundary;
        for (let r = 0; r < rows; r++) {
          if (col.counts[r] > c.counts[r]) {
            c.counts[r] = col.counts[r];
            c.sources[r] = col;
          }
        }
      }
      upload(p, p.bins.length, c);
      p.bins.push(c);
    }
    p.left = left;
    p.length = length;
  }
  p.width = Math.ceil(length / step);
  p.step = step;
  p.offset = left;
}

function strip(canvas, pane, x, a, b, colorA, colorB, shared) {
  const {width, height} = canvas, ctx = canvas.getContext("2d");
  const dx = width / pane.width;
  ctx.clearRect(0, 0, width, height);
  const samples = pane.bins.map(c => c.meta);
  const first = samples.map(a), second = samples.map(b);
  const top = Math.max(1, ...first);
  const line = (points, color, maximum, fill) => {
    if (!points.length) return;
    ctx.beginPath();
    for (let i = 0; i < points.length; i++) {
      const y = height - 2 - (height - 6) * points[i] / maximum;
      if (i === 0) ctx.moveTo(0, y);
      ctx.lineTo((i + .5) * dx, y);
      if (i === points.length - 1) ctx.lineTo(points.length * dx, y);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    if (fill) {
      ctx.lineTo(points.length * dx, height);
      ctx.lineTo(0, height);
      ctx.fillStyle = color + "24";
      ctx.fill();
    }
  };
  const high = Math.max(top, ...second);
  line(first, colorA, shared ? high : top, true);
  line(second, colorB, shared ? high : Math.max(1, ...second), false);
  ctx.fillStyle = getComputedStyle(canvas).color;
  ctx.fillRect(Math.floor(x), 0, 1, height);
}

function paint() {
  dirty = false;
  const [left, right] = view ?? [origin, end];
  const length = Math.max(1, right - left);
  const css = getComputedStyle(document.body);
  const color = name => css.getPropertyValue("--" + name).trim();
  if (panes[0].renderer.palette !== $("#palette").value) {
    const stops = palettes[$("#palette").value].split(" ").map(hex => "#" + hex);
    for (const p of panes) p.root.querySelector(".ramp").style.background = "linear-gradient(90deg," + stops.join() + ")";
  }
  const frame = {palette: $("#palette").value, log: $("#scale").value === "log",
    maximum: 1, exposure: +$("#exposure").value, sigma: +$("#sigma").value};
  set($("#range"), `${right - left} epochs`);
  set($('output[for="sigma"]'), frame.sigma ? frame.sigma.toFixed(1) + "σ" : "Off");
  set($('output[for="exposure"]'), frame.exposure.toFixed(2) + "×");
  for (const p of panes) {
    prepare(p, left, length);
    for (const c of p.bins) frame.maximum = Math.max(c.maximum, frame.maximum);
  }
  // The trace can move under a stationary cursor between pointer events.
  if (hover && !drag) {
    hover = pointer(hover.pane, hover);
    readout(hover);
  }
  for (const p of panes) {
    const {canvas, bins, width, root, renderer} = p;
    const target = hover?.column?.idx ?? hover?.idx ?? selection?.idx ?? -1;
    const selected = Math.floor((target - left) / p.step);
    const x = (selected + .5) / width * canvas.width;
    const y = hover?.row == null ? -2 : (hover.row + .5) / rows * canvas.height;
    renderer.draw({...frame, x, y, start: p.start, length: width, valid: bins.length});
    strip(p.events, p, x, rate, m => m.top_spike_delta, color("sky"), color("amber"), false);
    strip(p.scatter, p, x, m => m.active_pages_4k, m => m.ideal_packed_pages_4k, color("mint"), color("sky"), true);
    const following = mode === "live" && !paused && !hover;
    const m = following ? bins.at(-1)?.meta : bins[selected] && p.columns[target - origin]?.meta;
    const update = (name, text) => set(root.querySelector("." + name), text);
    update("rate", m ? compact.format(rate(m)) + "/s" : "—");
    update("hitch", m ? "+" + compact.format(m.top_spike_delta) : "—");
    update("multiple", m ? m.scatter_ratio.toFixed(2) + "×" : "—");
    update("active", m ? m.active_pages_4k + " active" : "—");
    update("ideal", m ? m.ideal_packed_pages_4k + " ideal" : "—");
    update("bands", rows + " rows" + (p.step > 1 ? " · " + p.step + " epochs/bin" : ""));
    update("max", compact.format(frame.maximum));
    const ticks = root.querySelector(".axis").children;
    for (let i = 0; i < ticks.length; i++) {
      const idx = Math.round(i * (width - 1) / (ticks.length - 1));
      set(ticks[i], bins[idx] && (i === 0 || width >= ticks.length) ? ms(bins[idx].meta.start_ns) : "");
    }
  }
  set($("#engine"), panes[0].canvas.dataset.renderer);
}

function scrub(delta) {
  if (!selection) return;
  const {pane, idx} = selection;
  const i = clamp(idx + delta, origin, origin + pane.columns.length - 1);
  if (view && (i < view[0] || i >= view[1])) view = null;
  inspect(pane, i);
}

function pointer(p, e) {
  const rect = e.currentTarget.getBoundingClientRect();
  const fraction = clamp((e.clientX - rect.left) / rect.width, 0, .999999);
  let bin = Math.floor(fraction * p.width);
  if (e.currentTarget === p.events && p.width > rect.width) {
    // Several epochs can share a screen pixel. Pick the largest visible hitch.
    const pixel = Math.floor(fraction * rect.width);
    const a = Math.floor(pixel * p.width / rect.width);
    const b = Math.ceil((pixel + 1) * p.width / rect.width);
    for (let i = a; i < b && i < p.bins.length; ++i) {
      if (p.bins[i].meta.top_spike_delta > p.bins[bin]?.meta.top_spike_delta) bin = i;
    }
  }
  const row = e.currentTarget === p.canvas ?
    clamp(Math.floor((e.clientY - rect.top) / rect.height * rows), 0, rows - 1) : null;
  const displayed = p.bins[bin];
  const column = row === null ? displayed : displayed?.sources?.[row] ?? displayed;
  const {clientX, clientY, currentTarget} = e;
  return {fraction, row, column, idx: p.offset + bin * p.step, pane: p, clientX, clientY, currentTarget};
}

function readout({column: c, row}) {
  if (!c) return set($("#readout"), "No epoch in this run");
  const label = row === null ? "" : ` · ${rowLabel(row) || "Row " + row} · ${c.counts[row]} counts`;
  set($("#readout"), `Epoch ${c.idx} · ${ms(c.meta.start_ns)} · Phase ${c.meta.phase_id}${label}`);
}

function bind(p, canvas) {
  const brush = p.root.querySelector(".brush");
  canvas.onpointerdown = e => {
    if (!p.bins || !end || e.button !== 0) return;
    if (mode === "live" && !paused) pause(true);
    canvas.setPointerCapture(e.pointerId);
    drag = {...pointer(p, e), pan: e.shiftKey, left: p.offset, length: (view?.[1] ?? end) - p.offset};
  };
  canvas.onpointermove = e => {
    if (!p.bins) return;
    hover = pointer(p, e);
    readout(hover);
    if (drag) {
      if (drag.pan) {
        const d = Math.round((drag.fraction - hover.fraction) * drag.length);
        const left = clamp(drag.left + d, origin, end - drag.length);
        view = [left, left + drag.length];
      } else {
        brush.hidden = false;
        brush.style.left = Math.min(drag.fraction, hover.fraction) * 100 + "%";
        brush.style.width = Math.abs(drag.fraction - hover.fraction) * 100 + "%";
      }
    }
    invalidate();
  };
  canvas.onpointerup = e => {
    if (!drag) return;
    const hit = pointer(p, e);
    if (Math.abs(hit.fraction - drag.fraction) * canvas.clientWidth < 5) {
      // Keep the column visible at press even if a queued paint moves it.
      if (drag.column) {
        readout(drag);
        inspect(p, drag.column.idx);
      }
    } else if (!drag.pan) {
      view = [Math.min(hit.idx, drag.idx), Math.min(end, Math.max(hit.idx, drag.idx) + p.step)];
    }
    canvas.onpointercancel();
  };
  canvas.onpointercancel = () => {
    drag = hover = null;
    brush.hidden = true;
    invalidate();
  };
  canvas.onpointerleave = () => {
    hover = null;
    set($("#readout"), "Click to inspect · Drag to zoom · Shift + drag to pan");
    invalidate();
  };
  const resize = new ResizeObserver(() => {
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio));
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * devicePixelRatio));
    invalidate();
  });
  resize.observe(canvas);
}

function pane(side) {
  const root = $("#pane").content.firstElementChild.cloneNode(true);
  root.id = side;
  $("#panes").append(root);
  if (mode === "diff") set(root.querySelector(".side"), side);
  const [canvas, events, scatter] = root.querySelectorAll("canvas");
  const p = {side, root, canvas, events, scatter, columns: [], renderer: new Waterfall(canvas, rows, invalidate)};
  for (const el of [canvas, events, scatter]) {
    el.id = (side === "after" ? "after-" : "") + el.className;
    bind(p, el);
  }
  for (let i = 0; i < (mode === "diff" ? 3 : 5); i++) {
    root.querySelector(".axis").append(document.createElement("span"));
  }
  panes.push(p);
}

async function download(button) {
  const payload = {format: button.dataset.format};
  const selector = $("#export-module");
  if (sessionId == null) return;
  if (selector) payload.module_index = Number(selector.value);
  const res = await request("/api/export", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  });
  const link = document.createElement("a");
  link.download = res.headers.get("Content-Disposition").split('"')[1];
  link.href = URL.createObjectURL(await res.blob());
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

const dialog = $("#target-dialog");
const backends = {hook: "Live Function Hooks (Detours x64)", pss: "Zero-Patch Sampling", perf: "Linux perf"};
const badges = {matched: "Matched PDB", missing: "Missing PDB", mismatch: "Mismatch",
  forced: "Forced PDB", dwarf: "DWARF", none: "None"};
let target, searchTimer, processQuery = 0, busy = false;

function updateSetup() {
  const hooks = $('#backend option[value="hook"]');
  if (hooks) {
    set(hooks, target?.arch === "arm64" ? "Live Function Hooks (Detours ARM64)" : backends.hook);
    hooks.disabled = target?.hook_eligible === false;
    if (hooks.disabled && hooks.selected) $("#backend").value = "pss";
  }
  const hook = $("#backend").value === "hook";
  $("#max-functions").disabled = !hook;
  $("#counter-mode").disabled = $("#granularity").disabled = !hook;
  $("#capture-start").disabled = busy || sessionId == null || capture.active || !$("#backend").value ||
    !target || !$("#modules .include:checked") || !!$("#modules .associate:disabled");
}

function moduleRow(item, included) {
  const row = $("#module-row").content.firstElementChild.cloneNode(true);
  const find = selector => row.querySelector(selector);
  const checkbox = find(".include");
  checkbox.checked = included;
  checkbox.value = item.path;
  checkbox.setAttribute("aria-label", "Include " + item.name);
  set(find(".module-name"), item.name);
  find(".module-name").title = item.path;
  set(find(".address"), `0x${item.base_va.toString(16)}\n${item.byte_size.toLocaleString("en")} B`);
  set(find(".named"), `${item.named_function_count} / ${item.function_count}`);
  const badge = find(".pdb-badge");
  set(badge, badges[item.pdb_status] ?? item.pdb_status);
  badge.dataset.state = item.pdb_status;
  badge.title = item.resolved_pdb_path || item.embedded_pdb_path;
  const path = find(".pdb-path");
  path.setAttribute("aria-label", ".pdb path for " + item.name);
  path.value = badge.title;
  find("form").onsubmit = async event => {
    event.preventDefault();
    const button = find(".associate");
    if (button.disabled || busy) return;
    button.disabled = true;
    updateSetup();
    notice("");
    try {
      const result = await api(`/api/process/${target.pid}/pdb`, {
        module_path: item.path, pdb_path: path.value.trim(), force: find(".force").checked,
      });
      row.replaceWith(moduleRow(result.module, checkbox.checked));
    } catch (error) {
      if (dialog.open && row.isConnected) notice(error);
    } finally {
      button.disabled = false;
      updateSetup();
    }
  };
  return row;
}

function placeholder(table, message) {
  const body = $(table);
  body.replaceChildren();
  const cell = body.insertRow().insertCell();
  cell.colSpan = table === "#processes" ? 4 : 6;
  cell.className = "empty";
  set(cell, message);
}

async function selectProcess(process, button) {
  const selected = target = {...process};
  notice("");
  for (const b of $("#processes").querySelectorAll("button")) b.setAttribute("aria-pressed", b === button);
  set($("#selected-process"), `${process.name} · PID ${process.pid}`);
  placeholder("#modules", "Reading modules…");
  updateSetup();
  try {
    const {modules} = await api(`/api/process/${process.pid}/modules`);
    if (target !== selected) return;
    if (!modules.length) return placeholder("#modules", "No modules available.");
    $("#modules").replaceChildren(...modules.map((m, i) => moduleRow(m, i === 0)));
    updateSetup();
  } catch (error) {
    if (target !== selected) return;
    placeholder("#modules", "Could not read modules.");
    notice(error);
  }
}

function queryProcesses(delay = 0) {
  target = null;
  notice("");
  set($("#selected-process"), "");
  placeholder("#processes", "Finding processes…");
  placeholder("#modules", "Select a process to inspect its modules.");
  updateSetup();
  const query = ++processQuery;
  clearTimeout(searchTimer);
  searchTimer = setTimeout(async () => {
    try {
      const {processes} = await api("/api/processes?q=" + encodeURIComponent($("#proc-search").value));
      if (query !== processQuery) return;
      if (!processes.length) return placeholder("#processes", "No matching processes.");
      $("#processes").replaceChildren();
      for (const process of processes) {
        const row = $("#processes").insertRow();
        row.dataset.pid = process.pid;
        set(row.insertCell(), String(process.pid));
        const button = document.createElement("button");
        button.disabled = !process.attachable || process.is_self;
        button.setAttribute("aria-pressed", false);
        set(button, process.name);
        row.insertCell().append(button);
        set(row.insertCell(), process.arch);
        const path = row.insertCell();
        path.className = "path";
        path.title = process.exe_path;
        set(path, process.exe_path);
        if (!button.disabled) row.onclick = () => selectProcess(process, button);
      }
    } catch (error) {
      if (query !== processQuery) return;
      placeholder("#processes", "Could not list processes.");
      notice(error);
    }
  }, delay);
}

function renderStatus(status) {
  const hook = status.capture_backend === "hook";
  $("#live-controls").hidden = sessionId == null || (!status.active && !status.pid);
  set($("#target-status"), `${status.active ? "PID" : "Detached · PID"} ${status.pid ?? "—"} / ${status.target_name}`);
  $("#target-status").title = status.message;
  set($("#hook-status"), hook ? `Hooked ${status.hooked_functions} (${status.skipped_functions} skipped)` :
    backends[status.capture_backend] ?? status.capture_backend);
  $("#hook-status").title = Object.entries(status.skipped_reasons).map(([k, v]) => k + ": " + v).join("\n");
  const now = performance.now();
  if (!status.active || !rateSample || now - rateSample.time >= 500) {
    const events = status.active && rateSample ?
      Math.max(0, status.total_events - rateSample.total) * 1000 / (now - rateSample.time) : 0;
    set($("#event-rate"), "Events/s: " + compact.format(events));
    rateSample = status.active ? {time: now, total: status.total_events} : null;
  }
  const losses = ["Drops: " + status.ring_drops];
  if (status.registration_drops) losses.push("Registration drops: " + status.registration_drops);
  if (status.saturated_counts) losses.push("Saturated counts: " + status.saturated_counts);
  if (status.incomplete_tail) losses.push("Last interval incomplete");
  set($("#ring-drops"), losses.join(" · "));
  $("#ring-drops").toggleAttribute("data-loss", status.ring_drops > 0 || losses.length > 1);
  set($("#drain-time"), "Drain: " + (status.last_drain_ns / 1000).toFixed(1) + " µs");
  for (const button of document.querySelectorAll("#live-controls .buttons button")) {
    const counter = button.dataset.counterMode;
    const options = counter ? capabilities.counter_modes : capabilities.granularities;
    const value = counter ?? button.dataset.granularity;
    button.setAttribute("aria-pressed", value === (counter ? status.counter_mode : status.granularity));
    button.disabled = busy || !status.active || !status.supports_live_toggle || !options?.includes(value);
  }
  $("#detach").hidden = !status.active;
  $("#detach").disabled = busy || !status.active;
  updateSetup();
}

function receiveStatus(status, stats) {
  const detached = capture.active && !status.active;
  capture = status;
  statusRevision++;
  renderStatus(status);
  if (Array.isArray(stats)) {
    const hadRankings = durations.length > 0;
    durations = stats;
    if (showDurations || hadRankings !== (stats.length > 0)) renderInspector(showDurations);
  }
  if (detached) connect(); // Fetch the entire replay, including epochs outside the live ring.
}

async function pollStatus() {
  const revision = statusRevision;
  try {
    if (!busy && sessionId != null && capture.active && socket?.readyState === WebSocket.OPEN) {
      const {status, top_durations} = await api("/api/capture/status");
      if (revision === statusRevision) receiveStatus(status, top_durations);
    }
  } catch (error) {
    if (revision === statusRevision) notice(error);
  } finally {
    setTimeout(pollStatus, 1000);
  }
}

async function command(action, body = {}) {
  if (busy || sessionId == null) return;
  busy = true;
  const revision = ++statusRevision;
  notice("");
  renderStatus(action === "config" ? {...capture, ...body} : capture);
  try {
    const {status} = await api("/api/capture/" + action, body);
    if (action === "start") dialog.close();
    else if (revision === statusRevision) receiveStatus(status);
  } catch (error) {
    // A failed first poll can leave a native handle awaiting a stop retry.
    if (action === "start") {
      const result = await api("/api/capture/status").catch(() => null);
      if (revision === statusRevision && result?.status.active) {
        dialog.close();
        receiveStatus(result.status);
      }
    }
    notice(error);
  } finally {
    busy = false;
    renderStatus(capture);
  }
}

function setupController(meta) {
  capabilities = meta.capabilities;
  dialog.classList.toggle("no-pdb", !capabilities.supports_pdb);
  for (const backend of capabilities.backends ?? []) $("#backend").add(new Option(backends[backend] ?? backend, backend));
  if (!$("#backend").length) $("#backend").add(new Option("No capture backends available", ""));
  for (const button of document.querySelectorAll("#live-controls .buttons button")) {
    const counter = button.dataset.counterMode;
    const options = counter ? capabilities.counter_modes : capabilities.granularities;
    const value = counter ?? button.dataset.granularity;
    const select = $(counter ? "#counter-mode" : "#granularity");
    if (options?.includes(value)) select.add(new Option(button.textContent, value));
    button.onclick = () => command("config", counter ? {counter_mode: value} : {granularity: value});
  }
  if (capabilities.counter_modes?.includes("ring_simd")) $("#counter-mode").value = "ring_simd";
  $("#target-btn").hidden = !!capabilities.fixed_target;
  $("#target-btn").onclick = () => {
    $("#capture-form").before($("#notice"));
    dialog.showModal();
    queryProcesses();
  };
  $("#target-close").onclick = () => dialog.close();
  dialog.onclose = () => {
    processQuery++;
    clearTimeout(searchTimer);
    target = null;
    $("nav").after($("#notice"));
    notice("");
  };
  $("#proc-refresh").onclick = () => queryProcesses();
  $("#proc-search").oninput = () => queryProcesses(180);
  $("#modules").onchange = $("#backend").onchange = updateSetup;
  $("#capture-form").onsubmit = event => {
    event.preventDefault();
    if ($("#capture-start").disabled) return;
    const selected = document.querySelectorAll("#modules .include:checked");
    const backend = $("#backend").value;
    command("start", {
      pid: target.pid, capture_backend: backend,
      counter_mode: backend === "hook" ? $("#counter-mode").value || undefined : undefined,
      granularity: backend === "hook" ? $("#granularity").value || undefined : undefined,
      module_paths: Array.from(selected, box => box.value),
      symbol_filter: $("#symbol-filter").value,
      max_functions: backend === "hook" ? $("#max-functions").valueAsNumber : undefined,
      epoch_ms: $("#epoch-ms").valueAsNumber,
    });
  };
  $("#detach").onclick = () => command("stop");
  $("#show-durations").onclick = () => renderInspector(true);
  $("#show-spikes").onclick = () => renderInspector(false);
  if (!capabilities.fixed_target && !capture.active && !meta.total_epochs) $("#target-btn").click();
  pollStatus();
}

function clearSession() {
  sessionId = null;
  $("#capture-start").disabled = true;
  labels = labelsByMode = rateSample = view = selection = hover = drag = null;
  paused = false;
  origin = end = 0;
  durations = spikes = [];
  renderInspector(false);
  set($("#epoch"), "Select an epoch");
  set($("#phase"), "");
  set($("#entropy"), "");
  set($("#readout"), "Click to inspect · Drag to zoom · Shift + drag to pan");
  if (panes.length > 1) {
    panes.pop().root.remove();
    $("#comparison").hidden = true;
    set($("#before .side"), "");
  }
  const [p] = panes;
  p.columns = [];
  p.bins = null;
  p.root.querySelector(".brush").hidden = true;
  $("#export-module")?.remove();
  $("#live-controls").hidden = true;
  invalidate();
}

function applyMeta(meta) {
  document.body.dataset.mode = mode = meta.mode;
  rows = meta.rows;
  sessionId = meta.session_id;
  set($("#runtime"), meta.runtime.badge_text);
  if (mode !== "live") paused = false;
  set($("#mode"), paused ? "Paused" : mode);
  $("#pause").hidden = mode !== "live";
  set($("#pause"), paused ? "▶ Resume" : "Ⅱ Pause");
  if (meta.has_controller) {
    if (dialog.open && !capture.active && meta.capture_status.active) dialog.close();
    capture = meta.capture_status;
    statusRevision++;
    if (!capabilities) setupController(meta);
    renderStatus(capture);
  }
  if (meta.export_modules && !$("#export-module")) {
    const selector = document.createElement("select");
    selector.id = "export-module";
    selector.setAttribute("aria-label", "Export module");
    meta.modules.forEach((m, i) => selector.add(new Option(m.name, String(i))));
    $("header .buttons").before(selector);
  }
}

async function start() {
  const meta = await api("/api/meta");
  document.body.dataset.frames = "0";
  applyMeta(meta);
  pane("before");
  if (mode === "diff") pane("after");
  for (const el of document.querySelectorAll("[data-format]")) {
    el.onclick = () => download(el).catch(notice);
  }
  $("#theme").onclick = () => {
    const {dataset} = document.documentElement;
    dataset.theme = dataset.theme === "dark" ? "light" : "dark";
    invalidate();
  };
  $("#pause").onclick = () => pause(!paused);
  $("#reset").onclick = () => { view = null; invalidate(); };
  $("#peak").onclick = inspectPeak;
  $("#prev").onclick = () => scrub(-1);
  $("#next").onclick = () => scrub(1);
  $("nav").oninput = invalidate;
  $("#grouping").onchange = connect;
  $("#symbols").onchange = () => {
    renderInspector(showDurations);
    if (hover) readout(hover);
    invalidate();
  };
  connect();
  let ticks = 0, time = performance.now();
  function animate(now) {
    if (dirty) { paint(); ticks++; }
    if (now - time >= 1000) {
      set($("#fps"), ticks ? Math.round(ticks * 1000 / (now - time)) + " FPS" : "Idle");
      ticks = 0;
      time = now;
    }
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);
}
start().catch(notice);
