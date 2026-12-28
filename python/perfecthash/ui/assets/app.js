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
const notice = error => set($("#notice"), String(error));
const panes = [];
let mode, rows, labels, origin = 0, end = 0, view, hover, selection, drag;
let paused = false, dirty = true, socket, retry, generation = 0;
const invalidate = () => { dirty = true; };

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw Error(`${url} · HTTP ${response.status}`);
  return response;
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
  const {meta, data} = unpack(buffer);
  labels = meta.row_labels;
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
  notice("");
  if (!paused) view = null;
  invalidate();
  if (!selection || (!paused && (!hello || selection.idx < origin))) inspectPeak();
}

// Subscribe before the initial GET. Ignore the overlap and resync on gaps.
function connect() {
  const id = ++generation;
  clearTimeout(retry);
  socket?.close();
  if (mode !== "live" || paused) {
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
      document.body.dataset.frames = String(+document.body.dataset.frames + 1);
      if (pending) return pending.push(data);
      append(data);
      if (end >= refreshAt || (awaitingActivity && panes[0].columns.at(-1)?.meta.total_events)) connect();
      return;
    }
    const control = JSON.parse(data);
    if (control.type !== "hello") return;
    try {
      await load(id, control);
      if (id !== generation) return;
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

async function inspect(pane, idx) {
  const current = selection = {pane, idx};
  invalidate();
  const side = mode === "diff" ? pane.side.toUpperCase() + " · " : "";
  set($("#epoch"), `${side}Epoch ${idx}`);
  set($("#phase"), "");
  set($("#entropy"), "");
  $("#spikes").replaceChildren();
  try {
    const res = await request(`/api/epoch/${idx}/spikes?top=25&side=${pane.side}`);
    const {epoch, spikes} = await res.json();
    if (selection !== current) return;
    set($("#phase"), "Phase " + epoch.phase_id);
    set($("#entropy"), `${ms(epoch.start_ns)} · ${epoch.entropy_bits.toFixed(2)} bits · ${epoch.total_events.toLocaleString("en")} events`);
    for (const s of spikes) {
      const li = document.createElement("li");
      const add = (tag, value) => {
        const node = document.createElement(tag);
        node.textContent = value;
        return li.appendChild(node);
      };
      add("strong", s.symbol);
      add("span", `${s.count} / ${s.prior_ema.toFixed(1)}`);
      add("b", signed(s.delta)).className = "delta";
      const page = "0x" + (BigInt(s.entry_va) >> 12n).toString(16);
      add("small", `${s.module} · VA ${s.entry_va} · ${s.byte_size} B\nPage ${page} · ${s.pages_4k} × 4 KiB · ${s.sigma.toFixed(2)}σ`);
      $("#spikes").append(li);
    }
    if (!spikes.length) set($("#spikes"), "No active functions in this epoch.");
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
  const label = row === null ? "" : ` · ${labels[row] || "Row " + row} · ${c.counts[row]} counts`;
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

async function start() {
  const meta = await (await request("/api/meta")).json();
  document.body.dataset.frames = "0";
  document.body.dataset.mode = mode = meta.mode;
  rows = meta.rows;
  set($("#runtime"), meta.runtime.badge_text);
  set($("#mode"), mode);
  pane("before");
  if (mode === "diff") pane("after");
  if (meta.export_modules) {
    const selector = document.createElement("select");
    selector.id = "export-module";
    selector.setAttribute("aria-label", "Export module");
    meta.modules.forEach((m, i) => selector.add(new Option(m.name, String(i))));
    $("header .buttons").before(selector);
  }
  for (const el of document.querySelectorAll("[data-format]")) {
    el.onclick = () => download(el).catch(notice);
  }
  $("#theme").onclick = () => {
    const {dataset} = document.documentElement;
    dataset.theme = dataset.theme === "dark" ? "light" : "dark";
    invalidate();
  };
  $("#pause").hidden = mode !== "live";
  $("#pause").onclick = () => pause(!paused);
  $("#reset").onclick = () => { view = null; invalidate(); };
  $("#peak").onclick = inspectPeak;
  $("#prev").onclick = () => scrub(-1);
  $("#next").onclick = () => scrub(1);
  $("nav").oninput = invalidate;
  $("#grouping").onchange = connect;
  if (mode === "live") pause(false);
  else connect();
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
