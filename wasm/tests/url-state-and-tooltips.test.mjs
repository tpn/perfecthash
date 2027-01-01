// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";
import * as wasmSdk from "../js/perfecthash-wasm.mjs";

// The guide build runs Node without installing the separate UI project's npm
// packages. Supply just the controls and browser events used by these scripts.
function element(attrs = {}, textContent = "") {
  const classes = new Set((attrs.class || "").split(" "));
  const node = new EventTarget();
  const children = new Map();
  return Object.assign(node, {
    textContent, id: attrs.id, dataset: {}, value: "",
    classList: {
      contains: (name) => classes.has(name),
      add: (name) => classes.add(name),
      toggle: (name, on) => on ? classes.add(name) : classes.delete(name),
    },
    getAttribute: (key) => attrs[key] ?? null,
    setAttribute: (key, value) => { attrs[key] = value; },
    hasAttribute: (key) => key in attrs,
    include(selector, ...nodes) {
      children.set(selector, nodes);
      for (const child of nodes) child.parentElement = node;
    },
    querySelectorAll: (selector) => children.get(selector) || [],
    querySelector: (selector) => children.get(selector)?.[0] || null,
    matches(selector) {
      return selector.startsWith(".") ? classes.has(selector.slice(1))
        : selector.slice(1, -1) in attrs;
    },
    closest(selector) {
      for (let el = node; el; el = el.parentElement) {
        if (selector.split(", ").some((s) => el.matches(s))) return el;
      }
      return null;
    },
    contains(target) {
      for (let el = target; el; el = el.parentElement) if (el === node) return true;
      return false;
    },
    emit(type) { node.dispatchEvent(new Event(type, { cancelable: true })); },
    getBoundingClientRect: () => ({ top: 200 }),
    scrollIntoView() { node.scrolled = true; },
  });
}

function page(search = "") {
  const document = element();
  document.readyState = "loading";
  const ids = new Map();
  document.getElementById = (id) => ids.get(id) || null;
  const window = element();
  const url = new URL("https://example.org/guide/" + search);
  window.location = url;
  window.history = {
    state: { saved: 1 },
    replaceState(state, _, href) {
      assert.equal(state, this.state);
      url.href = new URL(href, url).href;
    },
  };
  window.requestAnimationFrame = (callback) => callback();
  const context = vm.createContext({ document, window, URL, setTimeout, clearTimeout });
  function load(...scripts) {
    for (const script of scripts) {
      const file = new URL("../../docs/guide/assets/" + script + ".js", import.meta.url);
      vm.runInContext(readFileSync(file, "utf8"), context, { filename: file.pathname });
    }
  }
  function ready() {
    document.readyState = "interactive";
    document.emit("DOMContentLoaded");
  }
  return { window, document, ids, url, context, load, ready };
}

function benchmarkPage(hash) {
  const { document, window, url, context, load, ready } = page(hash);
  const root = element();
  document.include("[data-ph-benchmarks-hub]", root);
  document.body = element();
  document.documentElement = element();
  Object.assign(context, {
    URLSearchParams, CSS: { escape: String }, MutationObserver: class { observe() {} },
  });
  // Match the hub's replacement of its controls on every render.
  let html;
  Object.defineProperty(root, "innerHTML", {
    get: () => html,
    set(value) {
      html = value;
      for (const attr of ["sota-machine", "sota-case", "hw-search"]) {
        const input = element();
        input.focus = () => {};
        root.include(`[data-${attr}]`, input);
      }
      root.include("[data-sota-cat]", element({ "data-sota-cat": "caller_id_100k" }));
      root.include("[data-hw-kind]", element({ "data-hw-kind": "gpu" }));
      root.include("[data-hw-jump]", element({ "data-hw-jump": "nvidia-gb300" }));
    },
  });
  load("benchmarks-data", "ph-benchmarks");
  ready();
  return { root, window, url, data: context.PERFECTHASH_BENCHMARKS_DATA };
}

test("SOTA category links reset hardware, workload and metric like the buttons", () => {
  const { root, window, url, data } = benchmarkPage("#tab=sota");
  const sortedColumn = () => root.innerHTML.match(/is-sorted" data-sort-table="sota" data-sort-key="([^"]+)"/)?.[1];
  assert.equal(sortedColumn(), "batch_ns");
  const cpu = data.sota_matrix.find(r => r.category_id === "caller_id_100k" && r.machine_id === "apple-m1");
  for (const [key, value] of [["machine", cpu.machine_id], ["case", cpu.case_label]]) {
    const control = root.querySelector(`[data-sota-${key}]`);
    control.value = value;
    control.emit("change");
  }
  assert.match(root.innerHTML, /value="apple-m1" selected/);
  url.hash = "#tab=sota&cat=gpu_50m_and_probe";
  window.emit("hashchange");
  const gpuRows = data.sota_matrix.filter(r => r.category_id === "gpu_50m_and_probe");
  assert.ok(root.innerHTML.includes(`${gpuRows.length} measurements`));
  assert.match(root.innerHTML, /value="build_mkeys_s" selected/);
  assert.equal(sortedColumn(), "build_mkeys_s");
  root.querySelector("[data-sota-cat]").emit("click");
  assert.equal(url.hash, "#tab=sota&cat=caller_id_100k");
  assert.match(root.innerHTML, /value="batch_ns" selected/);
  assert.equal(sortedColumn(), "batch_ns");
});

test("active and bare SOTA links restore the same defaults as a fresh visit", () => {
  const { root, window, url } = benchmarkPage("#tab=sota");
  const machine = root.querySelector("[data-sota-machine]");
  machine.value = "apple-m1";
  machine.emit("change");
  assert.match(root.innerHTML, /value="apple-m1" selected/);
  url.hash = "#tab=sota&cat=caller_id_100k";
  window.emit("hashchange");
  assert.match(root.innerHTML, /value="all" selected>All hardware/);
  for (const fragment of ["#tab=sota", "#tab-sota"]) {
    url.hash = "#tab=sota&cat=gpu_50m_and_probe";
    window.emit("hashchange");
    url.hash = fragment;
    window.emit("hashchange");
    assert.match(root.innerHTML, /value="batch_ns" selected/);
  }
});

test("probe-only SOTA workloads rank by the available probe rate", () => {
  const { root, data } = benchmarkPage("#tab=sota&cat=gpu_50m_and_probe");
  const probes = data.sota_matrix.filter(r => r.machine_id === "nvidia-b200" && r.protocol === "options");
  for (const [key, value] of [["machine", "nvidia-b200"], ["case", probes[0].case_label]]) {
    const control = root.querySelector(`[data-sota-${key}]`);
    control.value = value;
    control.emit("change");
  }
  assert.match(root.innerHTML, /is-sorted" data-sort-table="sota" data-sort-key="probe_gprobes_s"/);
  const rates = [...root.innerHTML.matchAll(/<td data-label="Probe rate [^>]+><span [^>]+>([\d.]+)/g)];
  const expected = Array.from(probes, r => r.probe_gprobes_s.toFixed(2)).sort((a, b) => b - a);
  assert.deepEqual(rates.map(m => m[1]), expected);
});

test("hardware links preserve compatible filters and reveal hidden targets", () => {
  const { root, window, url } = benchmarkPage("#tab=hardware");
  root.querySelector("[data-hw-kind]").emit("click");
  const search = root.querySelector("[data-hw-search]");
  search.value = "GB300";
  search.emit("input");
  root.querySelector("[data-hw-jump]").emit("click");
  assert.equal(url.hash, "#tab=hardware&hw=nvidia-gb300");
  assert.match(root.innerHTML, /is-active" data-hw-kind="gpu"/);
  assert.match(root.innerHTML, /value="GB300"/);
  assert.match(root.innerHTML, /is-focused" id="hw-card-nvidia-gb300"/);
  const nextSearch = root.querySelector("[data-hw-search]");
  nextSearch.value = "H100";
  nextSearch.emit("input");
  assert.equal(url.hash, "#tab=hardware");
  url.hash = "#tab=hardware&hw=apple-m1";
  window.emit("hashchange");
  assert.match(root.innerHTML, /is-focused" id="hw-card-apple-m1"/);
  url.hash = "#tab=hardware&hw=amd-ryzen-9-7950x3d-vcache";
  window.emit("hashchange");
  assert.match(root.innerHTML, /is-focused" id="hw-card-amd-ryzen-9-7950x3d-vcache"/);
  url.hash = "#tab=hardware&hw=amd-ryzen-9-7950x3d-freq";
  window.emit("hashchange");
  assert.match(root.innerHTML, /is-focused" id="hw-card-amd-ryzen-9-7950x3d-freq"/);
  root.querySelector("[data-hw-kind]").emit("click");
  assert.equal(url.hash, "#tab=hardware");
  assert.doesNotMatch(root.innerHTML, /is-focused" id="hw-card-/);
});

test("glossary covers every research key and registers in either script order", () => {
  for (const first of [true, false]) {
    const { context, load, ready } = page();
    const scripts = ["ph-tooltips", "ph-glossary-tips"];
    load(...(first ? scripts : scripts.reverse()), "research-data");
    ready();
    const terms = context.PerfectHashTooltips.getRegistry();
    assert.ok(Object.keys(terms).length >= 110);
    assert.deepEqual(Object.keys(terms), Object.keys(context.PERFECTHASH_GLOSSARY_TOOLTIPS));
    for (const key of Object.keys(context.PERFECTHASH_RESEARCH_DATA.tooltips)) {
      assert.ok(terms[key], key);
    }
    for (const [key, { title, html }] of Object.entries(terms)) {
      assert.match(key, /^[a-z0-9]+(-[a-z0-9]+)*$/);
      assert.ok(title.trim() && html.replace(/<[^>]*>/g, "").trim(), key);
      const prose = title + " " + html;
      assert.doesNotMatch(prose, /\u2014|&mdash;|\b(seamless|robust|leverage|delve)\b|it['’]s not\b/i, key);
      assert.doesNotMatch(prose, /\b(nv\d+|trent\w+|dgx|spark|fuse|volt|bolt|tornado|viper|leopard|tiger|n1x)\b/i, key);
      assert.doesNotMatch(prose, /\/(home|mnt)\/|\.nvidia\.com|\.tpn\.nyc|\b(nclsc|dlcluster|perfwg)\b/i, key);
      assert.doesNotMatch(prose, /\b(gr100|(?:vera_)?rubin|olympus|nvl72|sm\s*10\.7)\b/i, key);
    }
  }
});

test("hydrates static and late terms while leaving unknown keys alone", () => {
  const { document, context, load, ready } = page();
  const tip = element({ class: "ph-term-tip", "data-ph-tip": "fastrange" }, "FastRange");
  const late = element({ "data-ph-tip": "new" });
  document.include("[data-ph-tip]", tip, late);
  load("ph-glossary-tips", "ph-tooltips");
  ready();
  const api = context.PerfectHashTooltips;
  api.hydrate(document);
  assert.equal(tip.getAttribute("role"), "button");
  assert.equal(tip.getAttribute("tabindex"), "0");
  assert.equal(tip.getAttribute("aria-expanded"), "false");
  assert.equal(late.getAttribute("role"), null);
  api.register({ new: { title: "New", html: "<p>Added later</p>" } });
  assert.ok(late.classList.contains("ph-term-tip"));
  const detached = element({ "data-ph-tip": "mphf" });
  api.hydrate(detached);
  assert.equal(detached.getAttribute("role"), "button");
});

function tabset(ids, labels, group) {
  const root = element({ class: "panel-tabset", "data-tab-group": group });
  const tabs = labels.map((label, i) => {
    const id = "pane-" + ids.size;
    const classes = i ? "" : "active";
    const pane = element({ id, class: "tab-pane " + classes });
    const tab = element({ class: classes, "aria-controls": id }, label);
    tab.pane = pane;
    ids.set(id, pane);
    return tab;
  });
  root.include('.nav-tabs [role="tab"]', ...tabs);
  root.include(":scope > .tab-content > .tab-pane", ...tabs.map((tab) => tab.pane));
  root.tabs = tabs;
  return root;
}

function checkActive(root, index) {
  root.tabs.forEach((tab, i) => {
    assert.equal(tab.classList.contains("active"), i === index, tab.textContent);
    assert.equal(tab.getAttribute("aria-selected"), String(i === index));
    assert.equal(tab.pane.classList.contains("active"), i === index);
    assert.equal(tab.pane.classList.contains("show"), i === index);
  });
}

test("entrypoints synchronize, preserve the clicked tab's position and restore on navigation", () => {
  const { document, ids, window, url, load, ready } = page("?keep=1&lang=python#example");
  const a = tabset(ids, ["C (OnlineJit)", "C++17", "Python", "CUDA C++17", "CLI", "WebAssembly", "Rust"]);
  const b = tabset(ids, ["C (RawDog)", "C++17", "Python", "CUDA", "ph CLI", "WASM / JS", "Rust"]);
  const c = tabset(ids, ["C", "PerfectHashCreate"]);
  document.include(".panel-tabset", a, b, c);
  const target = element({ id: "example" });
  a.tabs[2].pane.include("h3", target);
  ids.set("example", target);
  load("ph-url-state");
  ready();
  checkActive(a, 2);
  checkActive(b, 2);
  assert.ok(target.scrolled);
  let scroll = 0;
  window.scrollBy = ({ top }) => { scroll += top; };
  b.tabs[0].getBoundingClientRect = () => ({ top: a.tabs[0].pane.classList.contains("active") ? 290 : 200 });
  for (const [i, slug] of ["c", "cpp", "python", "cuda", "cli", "wasm", "rust"].entries()) {
    b.tabs[i].emit("click");
    checkActive(a, i);
    checkActive(b, i);
    assert.equal(url.searchParams.get("lang"), slug);
    assert.equal(url.hash, "#example");
    assert.equal(url.searchParams.get("keep"), "1");
    if (i === 4) checkActive(c, 1);
  }
  assert.equal(scroll, 90);
  url.search = "?lang=cli";
  window.emit("popstate");
  checkActive(b, 4);
  url.search = "";
  window.emit("popstate");
  checkActive(a, 2); // The fragment alone unveils its pane.
  checkActive(b, 0);
});

test("named groups and local tabs persist independently of language and app tabs", () => {
  const { document, ids, window, url, load, ready } = page("?tab=python_api&lang=rust#chapter");
  const a = tabset(ids, ["Linux", "Windows"], "os");
  const b = tabset(ids, ["Windows", "Linux"], "os");
  const arch = tabset(ids, ["Arm", "x64"], "arch");
  const local = tabset(ids, ["Start", "Step 2: Generate!"]);
  const other = tabset(ids, ["Alpha", "Beta"]);
  document.include(".panel-tabset", a, b, arch, local, other);
  load("ph-url-state");
  ready();
  arch.tabs[1].emit("click");
  a.tabs[1].emit("click");
  local.tabs[1].emit("click");
  other.tabs[1].emit("click");
  checkActive(b, 0);
  assert.deepEqual(url.searchParams.getAll("tab"), ["python_api", "arch:x64", "os:windows"]);
  assert.equal(url.searchParams.get("t0"), "step-2-generate");
  assert.equal(url.searchParams.get("t1"), "beta");
  assert.equal(url.searchParams.get("lang"), "rust");
  assert.equal(url.hash, "#chapter");
  const saved = url.search;
  url.search = "?tab=os:linux";
  window.emit("popstate");
  checkActive(a, 0);
  checkActive(b, 1);
  checkActive(local, 0);
  url.search = saved;
  window.emit("popstate");
  checkActive(a, 1);
  checkActive(local, 1);
  checkActive(other, 1);
  checkActive(arch, 1);
});

test("language variants and tabsets with different options round-trip", () => {
  const { document, ids, window, url, load, ready } = page();
  const a = tabset(ids, ["C (OnlineJit)", "C (RawDog)", "Python"]);
  const b = tabset(ids, ["C", "Rust"]);
  document.include(".panel-tabset", a, b);
  load("ph-url-state");
  ready();
  a.tabs[1].emit("click");
  assert.equal(url.searchParams.get("lang"), "c");
  window.emit("popstate");
  checkActive(a, 1);
  checkActive(b, 0);
  b.tabs[1].emit("click");
  assert.equal(url.searchParams.get("lang"), "rust");
  window.emit("popstate");
  checkActive(a, 1);
  checkActive(b, 1);
  b.tabs[0].emit("click");
  assert.equal(url.search, "?lang=c");
  checkActive(a, 0);
});

test("an incoming hex permalink reveals the filtered row below the pinned navbar", () => {
  const { document, ids, window, url, load, ready } = page("?q=missing#0xE00400AB");
  const root = element({ "data-ph-filter-root": "errors" });
  const row = element({ "data-ph-filter-item": "" }, "Duplicate key");
  const code = element({ id: "0xe00400ab" });
  row.include("code", code);
  root.include("[data-ph-filter-query]", element());
  root.include("[data-ph-filter-item]", row);
  document.include("[data-ph-filter-root]", root);
  ids.set(code.id, code);
  ids.set("quarto-header", { getBoundingClientRect: () => ({ bottom: 78 }) });
  let offset = 0;
  code.getBoundingClientRect = () => ({ top: 0 });
  window.scrollBy = ({ top }) => { offset = -top; };
  load("ph-url-state");
  ready();
  assert.ok(code.scrolled && !row.hidden);
  assert.ok(offset >= 78);
  assert.equal(url.search, "");
  assert.equal(url.hash, "#0xE00400AB");
});

test("filters combine text, select and pill state, then unveil permalink targets", async () => {
  const { document, ids, window, url, load, ready } = page("?q=Ok&group=Graph&keep=1#codes");
  const root = element({ "data-ph-filter-root": "errors" });
  const query = element();
  const count = element();
  const select = element();
  select.dataset.phFilterField = "group";
  select.options = ["all", "Graph", "Keys"].map((value) => ({ value }));
  const fail = element();
  fail.dataset = { phFilterBtn: "severity", phFilterVal: "Fail" };
  const success = element({ "data-ph-filter-item": "", "data-group": "Graph", "data-severity": "Success" }, "OK");
  const error = element({ id: "PH_E_KEYS", "data-ph-filter-item": "", "data-group": "Keys", "data-severity": "Fail" }, "Duplicate");
  error.tagName = "DETAILS";
  error.dataset.search = "0xE0040010";
  const hex = element({ id: "0xE0040010" });
  error.include("code", hex);
  ids.set(hex.id, hex);
  ids.set(error.id, error);
  root.include("[data-ph-filter-item]", success, error);
  root.include("[data-ph-filter-query]", query);
  root.include("[data-ph-filter-count]", count);
  root.include("[data-ph-filter-field]", select);
  root.include("[data-ph-filter-btn]", fail);
  document.include("[data-ph-filter-root]", root);
  load("ph-url-state");
  ready();
  assert.equal(query.value, "Ok");
  assert.equal(select.value, "Graph");
  assert.ok(!success.hidden && error.hidden);
  query.value = "duplicate 0xe004";
  query.emit("input");
  assert.equal(count.textContent, "0 of 2");
  select.value = "Keys";
  select.emit("change");
  fail.emit("click");
  assert.equal(count.textContent, "1 of 2");
  assert.ok(success.hidden && !error.hidden);
  assert.equal(fail.getAttribute("aria-pressed"), "true");
  assert.equal(url.searchParams.get("q"), "Ok");
  url.searchParams.set("lang", "rust");
  await new Promise((resolve) => setTimeout(resolve, 200));
  assert.equal(url.hash, "#codes");
  assert.deepEqual(Object.fromEntries(url.searchParams), {
    q: "duplicate 0xe004", group: "Keys", severity: "Fail", keep: "1", lang: "rust",
  });
  url.search = "?q=Ok&group=Graph&severity=Success&keep=1";
  window.emit("popstate");
  assert.equal(fail.getAttribute("aria-pressed"), "false");
  assert.ok(error.hidden);
  for (const target of [hex, error]) {
    url.hash = target.id;
    window.emit("hashchange");
    assert.ok(target.scrolled && error.open && !error.hidden);
    assert.equal(url.search, "?keep=1");
    assert.equal(query.value, "");
    assert.equal(select.value, "all");
    assert.equal(count.textContent, "2 of 2");
    url.hash = "";
    url.search = "?q=OK&keep=1";
    window.emit("popstate");
    assert.ok(error.hidden);
  }
  query.value = "";
  query.emit("input");
  await new Promise((resolve) => setTimeout(resolve, 200));
  assert.equal(url.search, "?keep=1");
});

test("wavy aurora background is disabled by default and toggles cleanly via calm button", () => {
  function runWithStorage(initialStorage = {}) {
    const store = new Map(Object.entries(initialStorage));
    const localStorage = {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => { store.set(k, String(v)); },
    };
    const observers = [];
    class MutationObserver {
      constructor(cb) { this.cb = cb; }
      observe() { observers.push(this.cb); }
    }
    const rootClasses = new Set();
    const dataset = {};
    let calmAttr = undefined;
    Object.defineProperty(dataset, "phCalm", {
      enumerable: true,
      get: () => calmAttr,
      set: (v) => {
        calmAttr = v;
        for (const cb of observers) cb();
      },
    });
    const documentElement = {
      dataset,
      classList: {
        contains: (name) => rootClasses.has(name),
        toggle: (name, on) => (on ? rootClasses.add(name) : rootClasses.delete(name)),
      },
    };
    let createdCanvases = 0;
    const bodyChildren = [];
    const makeDomNode = (tag) => {
      const node = element();
      const children = [];
      let parent = null;
      Object.assign(node, {
        tagName: tag.toUpperCase(),
        className: "",
        type: "",
        innerHTML: "",
        title: "",
        append(...items) {
          for (const item of items) children.push(item);
        },
        replaceChildren() { children.length = 0; },
        remove() {
          if (parent === body) {
            const idx = bodyChildren.indexOf(this);
            if (idx >= 0) bodyChildren.splice(idx, 1);
            parent = null;
          }
        },
        _setParent(p) { parent = p; },
        getContext() {
          return {
            createLinearGradient: () => ({ addColorStop() {} }),
            fillRect() {},
            setTransform() {},
            drawImage() {},
            globalAlpha: 1,
            fillStyle: null,
          };
        },
      });
      Object.defineProperties(node, {
        childElementCount: { get: () => children.length },
        isConnected: { get: () => parent === body },
      });
      return node;
    };
    const body = {
      prepend(node) {
        if (!bodyChildren.includes(node)) bodyChildren.unshift(node);
        node._setParent(body);
      },
    };
    const themeToggle = {
      inserted: [],
      before(...nodes) { this.inserted.push(...nodes); },
    };
    const document = element();
    document.documentElement = documentElement;
    document.body = body;
    document.createElement = (tag) => {
      if (tag === "canvas") createdCanvases += 1;
      return makeDomNode(tag);
    };
    document.querySelector = (sel) => {
      if (sel === ".quarto-color-scheme-toggle") return themeToggle;
      if (sel === ".ph-calm-toggle") return themeToggle.inserted.find((n) => n.className === "ph-calm-toggle") || null;
      if (sel === ".ph-serif-toggle") return themeToggle.inserted.find((n) => n.className === "ph-serif-toggle") || null;
      return null;
    };
    document.querySelectorAll = () => [];
    const context = vm.createContext({
      document,
      localStorage,
      MutationObserver,
      matchMedia: () => ({ matches: false, addEventListener() {} }),
    });
    for (const script of ["bitplane", "aurora"]) {
      const file = new URL("../../docs/guide/assets/" + script + ".js", import.meta.url);
      vm.runInContext(readFileSync(file, "utf8"), context, { filename: file.pathname });
    }
    document.emit("DOMContentLoaded");
    const calmBtn = document.querySelector(".ph-calm-toggle");
    return { documentElement, bodyChildren, calmBtn, store, getCreatedCanvases: () => createdCanvases };
  }

  // First visit: Calm mode on, zero aurora canvases or DOM backdrop nodes created.
  const fresh = runWithStorage();
  assert.equal(fresh.documentElement.classList.contains("ph-calm"), true);
  assert.equal(fresh.documentElement.dataset.phCalm, "true");
  assert.equal(fresh.calmBtn.getAttribute("aria-label"), "Calm mode");
  assert.equal(fresh.calmBtn.getAttribute("aria-pressed"), "true");
  assert.equal(fresh.bodyChildren.length, 0);
  assert.equal(fresh.getCreatedCanvases(), 0);

  // Clicking the button opts into the aurora background (3 curtain canvases + 3 ray brushes).
  fresh.calmBtn.emit("click");
  assert.equal(fresh.documentElement.classList.contains("ph-calm"), false);
  assert.equal(fresh.documentElement.dataset.phCalm, "false");
  assert.equal(fresh.calmBtn.getAttribute("aria-pressed"), "false");
  assert.equal(fresh.store.get("ph-calm-mode"), "false");
  assert.equal(fresh.bodyChildren.length, 1);
  assert.equal(fresh.bodyChildren[0].childElementCount, 3);
  assert.equal(fresh.getCreatedCanvases(), 6);

  // Clicking again disables it and tears down the aurora backdrop and canvases.
  fresh.calmBtn.emit("click");
  assert.equal(fresh.documentElement.classList.contains("ph-calm"), true);
  assert.equal(fresh.documentElement.dataset.phCalm, "true");
  assert.equal(fresh.calmBtn.getAttribute("aria-pressed"), "true");
  assert.equal(fresh.store.get("ph-calm-mode"), "true");
  assert.equal(fresh.bodyChildren.length, 0);

  // Explicit saved opt-in ("false") is honored on subsequent page loads.
  const optedIn = runWithStorage({ "ph-calm-mode": "false" });
  assert.equal(optedIn.documentElement.classList.contains("ph-calm"), false);
  assert.equal(optedIn.documentElement.dataset.phCalm, "false");
  assert.equal(optedIn.bodyChildren.length, 1);
  assert.equal(optedIn.bodyChildren[0].childElementCount, 3);
});

test("live demo places progress and results ahead of the spec matrix on phones and auto-reveals both", async () => {
  const css = readFileSync(
    new URL("../../docs/guide/assets/ph-benchmark.css", import.meta.url),
    "utf8"
  );
  assert.match(css, /\.ph-bench-run-output\s*\{[^}]*grid-column:\s*1\s*\/\s*-1;[^}]*grid-row:\s*2;/s);
  assert.match(css, /\.ph-bench-run-output:empty\s*\{\s*display:\s*none;\s*\}/);
  assert.match(
    css,
    /@media\s*\(max-width:\s*1259px\)\s*\{[\s\S]*?\.ph-bench-controls,\s*\.ph-bench-run-output,\s*\.ph-bench-spec-pane\s*\{[^}]*grid-column:\s*1;[^}]*grid-row:\s*auto;/
  );
  assert.match(
    css,
    /@media\s*\(max-width:\s*768px\)\s*\{[\s\S]*?\.ph-bench-kpis\s*\{[^}]*grid-template-columns:\s*repeat\(2,\s*minmax\(0,\s*1fr\)\);/
  );
  // Ensure the narrow 560px phone overrides appear after all equal-specificity base rules.
  const narrowMediaIdx = css.lastIndexOf("@media (max-width: 560px)");
  for (const baseSelector of [
    "\n.ph-bench-file-btn {",
    "\n.ph-bench-run-btn {",
    "\n.ph-bench-cancel-btn {",
    "\n.ph-bench-spec-pane {",
    "\n.ph-bench-results-box {",
    "\n.ph-bench-metric-pill {",
    "\n.ph-bench-meta-submit-btn {",
    "\n.ph-bench-fleet-strip {",
    "\n  .ph-bench-host {",
  ]) {
    const baseIdx = css.indexOf(baseSelector);
    const lastBaseIdx = css.slice(0, narrowMediaIdx).lastIndexOf(baseSelector);
    assert.ok(
      baseIdx > 0 && lastBaseIdx >= baseIdx && narrowMediaIdx > lastBaseIdx,
      `${baseSelector.trim()} must precede final 560px media overrides`
    );
  }

  async function mountDemo({
    compact = true,
    reducedMotion = false,
    calm = false,
    query = "",
    visualViewport = null,
    benchmarksData = null,
    fetchImpl = null,
    rects = {},
  } = {}) {
    const { document, window, ids, url, context, load, ready } = page();
    url.href = "https://example.org/demo/" + query;
    let isCompact = compact;
    window.innerWidth = isCompact ? 390 : 1440;
    window.innerHeight = isCompact ? 660 : 900;
    if (visualViewport) {
      window.visualViewport = visualViewport;
    }
    if (benchmarksData) {
      window.PERFECTHASH_BENCHMARKS_DATA = benchmarksData;
    }
    window.PERFECTHASH_WASM_SDK = {
      ...wasmSdk,
      supportsWasmSimd128: () => true,
    };
    const compactListeners = [];
    const compactMql = {
      get matches() {
        return isCompact;
      },
      addEventListener(type, fn) {
        if (type === "change") compactListeners.push(fn);
      },
    };
    window.matchMedia = (q) => {
      if (q.includes("max-width: 1259px")) return compactMql;
      return {
        matches: q.includes("prefers-reduced-motion: reduce") && reducedMotion,
        addEventListener() {},
      };
    };
    const scrollCalls = [];
    window.scrollBy = (opts) => {
      scrollCalls.push(opts);
    };
    ids.set("quarto-header", { getBoundingClientRect: () => ({ bottom: 56 }) });
    const rootClasses = new Set(calm ? ["ph-calm"] : []);
    document.documentElement = {
      clientWidth: window.innerWidth,
      clientHeight: window.innerHeight,
      classList: {
        contains: (name) => rootClasses.has(name),
      },
    };
    document.body = element();

    const host = element();
    const liveNodes = {};
    const openedDialogs = [];
    document.createElement = (tag) => {
      if (tag === "dialog") {
        const dlg = element();
        const alertEl = element({ id: "phb-submit-error" });
        dlg.alertEl = alertEl;
        dlg.include("#phb-submit-error", alertEl);
        dlg.include("#phb-verification-error", element());
        dlg.include("#phb-retry", element());
        dlg.include('[role="status"]', element());
        dlg.include("#phb-model", Object.assign(element(), { append() {}, options: [] }));
        dlg.include("#phb-other", element());
        dlg.include("#phb-publish", element());
        dlg.include("#phb-pr", element());
        dlg.showModal = () => {
          dlg.open = true;
          openedDialogs.push(dlg);
        };
        dlg.close = () => {
          dlg.open = false;
        };
        dlg.remove = () => {};
        return dlg;
      }
      return element();
    };
    const splitChildren = [];
    function syncSiblings() {
      for (let i = 0; i < splitChildren.length; i++) {
        splitChildren[i].parentNode = splitNode;
        splitChildren[i].nextElementSibling = splitChildren[i + 1] || null;
      }
    }
    const splitNode = {
      insertBefore(node, ref) {
        if (document.activeElement === node) {
          document.activeElement = null;
        }
        const curIdx = splitChildren.indexOf(node);
        if (curIdx >= 0) splitChildren.splice(curIdx, 1);
        if (!ref) {
          splitChildren.push(node);
        } else {
          const refIdx = splitChildren.indexOf(ref);
          splitChildren.splice(refIdx >= 0 ? refIdx : splitChildren.length, 0, node);
        }
        syncSiblings();
      },
    };
    let progRectState = rects.progress || { top: 625, bottom: 705, height: 80 };
    let specRectState = rects.spec || { top: 820, bottom: 1620, height: 800 };
    let html = "";
    Object.defineProperty(host, "innerHTML", {
      get: () => html,
      set(value) {
        html = value;
        progRectState = rects.progress || { top: 625, bottom: 705, height: 80 };
        if (value.includes('id="phb-results"') && rects.specAfterResults) {
          specRectState = rects.specAfterResults;
        }
        host.include("dialog.ph-bench-submit");
        host.include(".ph-bench-host", Object.assign(element(), { append() {} }));
        const outNode = element({ id: "phb-run-output" });
        const specNode = element({ id: "phb-spec-pane" });
        specNode.getBoundingClientRect = () => specRectState;
        splitChildren.length = 0;
        if (value.indexOf('id="phb-run-output"') < value.indexOf('id="phb-spec-pane"')) {
          splitChildren.push(outNode, specNode);
        } else {
          splitChildren.push(specNode, outNode);
        }
        syncSiblings();
        host.include("#phb-run-output", outNode);
        host.include("#phb-spec-pane", specNode);
        host.include("#phb-code-explorer", element());
        const dsSelect = element({ id: "phb-dataset" });
        dsSelect.value = "hologram-31016";
        liveNodes.dataset = dsSelect;
        host.include("#phb-dataset", dsSelect);
        const laySelect = element({ id: "phb-layout" });
        laySelect.value = "fastrange";
        liveNodes.layout = laySelect;
        host.include("#phb-layout", laySelect);
        const capSelect = element({ id: "phb-solve-cap" });
        capSelect.value = "512";
        liveNodes.solveCap = capSelect;
        host.include("#phb-solve-cap", capSelect);
        const staleBadge = element();
        staleBadge.hidden = value.includes("data-phb-results-stale hidden");
        liveNodes.stale = staleBadge;
        host.include("[data-phb-results-stale]", staleBadge);
        const fleetSlot = element({ id: "phb-fleet-slot" });
        fleetSlot.innerHTML = "";
        liveNodes.fleetSlot = fleetSlot;
        host.include("#phb-fleet-slot", fleetSlot);
        const submitBtns = [];
        const submitCount = (value.match(/data-phb-action="submit"/g) || []).length;
        for (let i = 0; i < submitCount; i++) {
          submitBtns.push(element({ "data-phb-action": "submit" }));
        }
        liveNodes.submitBtns = submitBtns;
        host.include('[data-phb-action="submit"]', ...submitBtns);
        const actions = element({ class: "ph-bench-left-actions" });
        actions.getBoundingClientRect = () =>
          rects.actions || { top: 560, bottom: 604 };
        host.include(".ph-bench-left-actions", actions);
        host.include('[data-phb-action="run"]', element());
        if (value.includes('data-phb-action="cancel"')) {
          host.include('[data-phb-action="cancel"]', element());
        } else {
          host.include('[data-phb-action="cancel"]');
        }
        if (value.includes('id="phb-progress"')) {
          const prog = element({ id: "phb-progress" });
          prog.getBoundingClientRect = () => progRectState;
          const fill = Object.assign(element(), { style: {} });
          const text = element();
          const pct = element();
          liveNodes.fill = fill;
          liveNodes.text = text;
          liveNodes.pct = pct;
          host.include("#phb-progress", prog);
          host.include("[data-phb-prog-fill]", fill);
          host.include("[data-phb-prog-text]", text);
          host.include("[data-phb-prog-pct]", pct);
        } else {
          host.include("#phb-progress");
        }
        if (value.includes('id="phb-results"')) {
          const res = element({ id: "phb-results" });
          res.getBoundingClientRect = () =>
            rects.results || { top: 530, bottom: 1380 };
          host.include("#phb-results", res);
        } else {
          host.include("#phb-results");
        }
        if (value.includes('id="phb-error"')) {
          const err = element({ id: "phb-error" });
          err.getBoundingClientRect = () =>
            rects.error || { top: 530, bottom: 600, height: 70 };
          host.include("#phb-error", err);
        } else {
          host.include("#phb-error");
        }
      },
    });
    document.include("[data-ph-benchmark]", host);
    document.include('script[src*="ph-benchmark.js"]', {
      src: "https://example.org/assets/ph-benchmark.js",
    });

    const suiteQueue = [];
    class FakeWorker {
      constructor() {
        this.listeners = new Map();
      }
      addEventListener(type, fn) {
        this.listeners.set(type, fn);
      }
      emitMessage(data) {
        this.listeners.get("message")?.({ data });
      }
      postMessage(msg) {
        if (msg.type === "init") {
          queueMicrotask(() => {
            this.emitMessage({
              id: msg.id,
              type: "result",
              payload: { abiVersion: 1, simd128Supported: true, hasAotFixtures: true },
            });
          });
          return;
        }
        if (msg.type === "runSuite") {
          suiteQueue.push({ worker: this, id: msg.id, config: msg.payload.config });
        }
      }
      terminate() {}
    }

    Object.assign(context, {
      location: url,
      history: window.history,
      navigator: {
        userAgent:
          "Mozilla/5.0 (iPhone; CPU iPhone OS 18_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Mobile/15E148 Safari/604.1",
        maxTouchPoints: 5,
        hardwareConcurrency: 6,
      },
      Worker: FakeWorker,
      AbortController,
      URLSearchParams,
      ...(fetchImpl ? { fetch: fetchImpl } : {}),
    });

    load("ph-benchmark");
    ready();
    await new Promise((resolve) => setTimeout(resolve, 0));
    return {
      host,
      document,
      window,
      scrollCalls,
      suiteQueue,
      liveNodes,
      openedDialogs,
      splitChildren,
      setProgRect(next) {
        progRectState = next;
      },
      setSpecRect(next) {
        specRectState = next;
      },
      setCompact(next) {
        isCompact = next;
        for (const fn of compactListeners) fn();
      },
    };
  }

  const sampleReport = {
    suiteMode: "tier_matrix",
    dataset: {
      id: "hologram-31016",
      label: "HologramWorld-31016",
      numberOfKeys: 31016,
      keyBits: 32,
      keysVerified: true,
    },
    configuration: {
      layoutId: "fastrange",
      layoutName: "FastRange (~2.10N)",
      hashFunctionId: 5,
      hashFunctionName: "XorShiftMultiplyRX",
      presetId: "standard",
      maxSolveAttempts: 512,
      samples: 7,
      simd128Supported: true,
      usedFixedSeed: true,
      solvePolicy: {
        perTryLabel: "~0.01%/try",
        withinBudgetLabel: "4.9%",
        attemptsFor99: 46050,
        isUpperBound: true,
        resized2x: false,
      },
      chmSkippedReason: null,
    },
    chmTable: {
      hashName: "XorShiftMultiplyRX",
      numberOfKeys: 31016,
      numberOfTableElements: 65152,
      assignedElementBytes: 2,
      bank1Elements: 32576,
      bank2Elements: 32576,
      tableBytes: 130304,
      bitsPerKey: 33.61,
      solveAttempts: 1,
      seeds: [1, 3, 0x1010, 0, 0],
    },
    results: [
      {
        id: "rawdog_wasm_simd128",
        tierCode: "RawDog_WASM_SIMD128",
        family: "perfecthash_chm",
        label: "RawDog-WASM JIT (SIMD128)",
        shortLabel: "RawDog SIMD128",
        isa: "wasm-simd128",
        tableBytes: 130304,
        bitsPerKey: 33.61,
        jitWarmUs: 310,
        jitBytes: 784,
        solveMs: 1.2,
        usedFixedSeed: true,
        driftPct: 1.1,
        checksum: 0x12345678,
        throughput: {
          minNsPerKey: 0.72,
          medianNsPerKey: 0.78,
          q1NsPerKey: 0.75,
          q3NsPerKey: 0.81,
          mkeysPerSec: 1282.1,
          peakMkeysPerSec: 1388.9,
          speedupVsJsMap: 14.6,
        },
        latency: null,
      },
      {
        id: "rawdog_wasm_scalar",
        tierCode: "RawDog_WASM_Scalar",
        family: "perfecthash_chm",
        label: "RawDog-WASM JIT (Scalar)",
        shortLabel: "RawDog Scalar",
        isa: "wasm32",
        tableBytes: 130304,
        bitsPerKey: 33.61,
        jitWarmUs: 240,
        jitBytes: 512,
        solveMs: 1.2,
        usedFixedSeed: true,
        driftPct: 1.0,
        checksum: 0x12345678,
        throughput: {
          minNsPerKey: 2.1,
          medianNsPerKey: 2.2,
          q1NsPerKey: 2.15,
          q3NsPerKey: 2.26,
          mkeysPerSec: 454.5,
          peakMkeysPerSec: 476.2,
          speedupVsJsMap: 5.18,
        },
        latency: {
          minNsPerLookup: 8.4,
          medianNsPerLookup: 8.9,
          iqrNsPerLookup: 0.4,
          mopsPerSec: 112.4,
          peakMopsPerSec: 119.0,
          speedupVsJsMap: 3.1,
        },
      },
      {
        id: "baseline_js_map",
        tierCode: "Baseline_JS_Map",
        family: "baseline",
        label: "JavaScript Map.get()",
        shortLabel: "JS Map",
        isa: "JS",
        tableBytes: 1116576,
        bitsPerKey: 288,
        estimatedFootprint: true,
        jitWarmUs: 0,
        jitBytes: 0,
        solveMs: 2.4,
        usedFixedSeed: false,
        driftPct: 1.5,
        checksum: 0x12345678,
        throughput: {
          minNsPerKey: 10.9,
          medianNsPerKey: 11.39,
          q1NsPerKey: 11.1,
          q3NsPerKey: 11.7,
          mkeysPerSec: 87.8,
          peakMkeysPerSec: 91.7,
          speedupVsJsMap: 1.0,
        },
        latency: {
          minNsPerLookup: 26.2,
          medianNsPerLookup: 27.6,
          iqrNsPerLookup: 1.1,
          mopsPerSec: 36.2,
          peakMopsPerSec: 38.2,
          speedupVsJsMap: 1.0,
        },
      },
    ],
  };

  // 1. Idle phone layout: #phb-run-output sits right between controls and #phb-spec-pane,
  //    and renders completely empty so CSS :empty hides its grid track.
  const phone = await mountDemo({ compact: true });
  const idleHtml = phone.host.innerHTML;
  const controlsIdx = idleHtml.indexOf('class="ph-bench-controls"');
  const outputIdx = idleHtml.indexOf('id="phb-run-output"></div>');
  const specIdx = idleHtml.indexOf('id="phb-spec-pane"');
  assert.ok(controlsIdx > 0 && outputIdx > controlsIdx && specIdx > outputIdx);
  assert.equal(phone.scrollCalls.length, 0);

  // 2. Pressing Run on a phone immediately renders #phb-progress ahead of #phb-spec-pane
  //    and scrolls it above the bottom viewport fold when clipped.
  phone.host.querySelector('[data-phb-action="run"]').emit("click");
  const runningHtml = phone.host.innerHTML;
  const progIdx = runningHtml.indexOf('id="phb-progress"');
  const runningSpecIdx = runningHtml.indexOf('id="phb-spec-pane"');
  assert.ok(progIdx > 0 && progIdx < runningSpecIdx);
  assert.equal(phone.scrollCalls.length, 1);
  assert.equal(phone.scrollCalls[0].behavior, "smooth");
  assert.ok(phone.scrollCalls[0].top > 0);
  assert.equal(phone.suiteQueue.length, 1);

  // Live worker progress updates mutate the active progress bar in place and
  // re-reveal it only when a multi-line status message grows its height past the bottom fold.
  const activeRun = phone.suiteQueue[0];
  phone.setProgRect({ top: 560, bottom: 680, height: 120 });
  activeRun.worker.emitMessage({
    id: activeRun.id,
    type: "progress",
    payload: {
      phase: "calibrate",
      percent: 46,
      detail: "[3/6 Mulshrolate2RX] Calibrating iteration budgets for >=55 ms measurement windows...",
    },
  });
  assert.equal(phone.liveNodes.fill.style.width, "46%");
  assert.equal(phone.liveNodes.pct.textContent, "46%");
  assert.match(phone.liveNodes.text.textContent, /Mulshrolate2RX/);
  assert.equal(phone.scrollCalls.length, 2);
  // Same-height subsequent progress ticks do not re-scroll.
  activeRun.worker.emitMessage({
    id: activeRun.id,
    type: "progress",
    payload: { phase: "measure", percent: 70, detail: "Measuring pass 2/7..." },
  });
  assert.equal(phone.scrollCalls.length, 2);

  // 3. Completing the run renders #phb-results ahead of #phb-spec-pane, leads with
  //    provenance + KPIs + bar chart ahead of fixed-seed prose notes, and scrolls #phb-results
  //    to the top of the phone viewport below the pinned navbar (56 + 16 = 72px).
  activeRun.worker.emitMessage({
    id: activeRun.id,
    type: "result",
    payload: sampleReport,
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  const doneHtml = phone.host.innerHTML;
  const resultsIdx = doneHtml.indexOf('id="phb-results"');
  const doneSpecIdx = doneHtml.indexOf('id="phb-spec-pane"');
  const metaIdx = doneHtml.indexOf('class="ph-bench-results-meta"');
  const kpiIdx = doneHtml.indexOf('class="ph-bench-kpis"');
  const barsIdx = doneHtml.indexOf('class="ph-bench-bars"');
  const fixedBannerIdx = doneHtml.indexOf("Fixed seed used");
  assert.ok(resultsIdx > 0 && resultsIdx < doneSpecIdx);
  assert.ok(metaIdx > resultsIdx && kpiIdx > metaIdx && barsIdx > kpiIdx && fixedBannerIdx > barsIdx);
  assert.match(doneHtml, /Measured:\s*<strong>HologramWorld-31016<\/strong>/);
  assert.equal(phone.liveNodes.stale.hidden, true);
  assert.equal(phone.scrollCalls.length, 3);
  assert.equal(phone.scrollCalls[2].top, 530 - 72);
  assert.equal(phone.scrollCalls[2].behavior, "smooth");

  // Changing Solve Budget, layout, or workload after a completed run keeps the provenance
  // label and marks the results stale; restoring the original budget clears the badge.
  phone.liveNodes.solveCap.value = "2048";
  phone.liveNodes.solveCap.emit("change");
  assert.equal(phone.liveNodes.stale.hidden, false);
  phone.liveNodes.solveCap.value = "512";
  phone.liveNodes.solveCap.emit("change");
  assert.equal(phone.liveNodes.stale.hidden, true);
  phone.liveNodes.layout.value = "classic";
  phone.liveNodes.layout.emit("change");
  assert.equal(phone.liveNodes.stale.hidden, false);
  phone.liveNodes.dataset.value = "synth-100k-u64-full";
  phone.liveNodes.dataset.emit("change");
  assert.match(phone.host.innerHTML, /Measured:\s*<strong>HologramWorld-31016<\/strong>/);
  assert.equal(phone.liveNodes.stale.hidden, false);

  // Running a CompactPilot-only workload (synth-100k-u64-full, where report.configuration.layoutId
  // is "compact_pilot" while state.layoutId stays at the dropdown value) keeps the stale badge hidden.
  phone.host.querySelector('[data-phb-action="run"]').emit("click");
  const pilotRun = phone.suiteQueue[1];
  pilotRun.worker.emitMessage({
    id: pilotRun.id,
    type: "result",
    payload: {
      ...sampleReport,
      dataset: {
        id: "synth-100k-u64-full",
        label: "Synthetic-100K (64-bit Full-Entropy)",
        numberOfKeys: 100000,
        keyBits: 64,
        keysVerified: true,
      },
      configuration: {
        ...sampleReport.configuration,
        layoutId: "compact_pilot",
        layoutName: "CompactPilot MPHF",
      },
      chmTable: null,
      compactPilotTable: {
        numberOfKeys: 100000,
        keyBits: 64,
        numberOfParts: 4,
        bucketsPerPart: 6000,
        slotsPerPart: 25300,
        remapCount: 1200,
        tableBytes: 32512,
        bitsPerKey: 2.6,
      },
    },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(phone.liveNodes.stale.hidden, true);

  // 4. Deliberate user scrolling down to #phb-spec-pane during a run suppresses
  //    mid-run nudges and preserves the visible #phb-spec-pane reading offset when
  //    #phb-results inserts above it on completion.
  const navigated = await mountDemo({
    compact: true,
    calm: true,
    rects: {
      spec: { top: 220, bottom: 1020, height: 800 },
      specAfterResults: { top: 1420, bottom: 2220, height: 800 },
    },
  });
  navigated.host.querySelector('[data-phb-action="run"]').emit("click");
  assert.equal(navigated.scrollCalls.length, 1);
  assert.equal(navigated.scrollCalls[0].behavior, "instant");
  navigated.window.emit("touchmove");
  navigated.setProgRect({ top: -180, bottom: -60, height: 120 });
  navigated.suiteQueue[0].worker.emitMessage({
    id: navigated.suiteQueue[0].id,
    type: "progress",
    payload: { phase: "measure", percent: 70, detail: "Measuring pass..." },
  });
  assert.equal(navigated.scrollCalls.length, 1);
  navigated.suiteQueue[0].worker.emitMessage({
    id: navigated.suiteQueue[0].id,
    type: "result",
    payload: sampleReport,
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(navigated.scrollCalls.length, 2);
  assert.equal(navigated.scrollCalls[1].top, 1420 - 220);
  assert.equal(navigated.scrollCalls[1].behavior, "instant");

  // 4b. When the user nudges touchmove slightly while #phb-progress is still on screen
  //     and a sliver of #phb-spec-pane peeks at the bottom, completion grows results
  //     in place without jumping past #phb-results, and Chm01-skipped runs label
  //     provenance from actually measured rows rather than the skipped Chm01 layout.
  const peeking = await mountDemo({
    compact: true,
    calm: true,
    rects: {
      progress: { top: 530, bottom: 610, height: 80 },
      spec: { top: 642, bottom: 1442, height: 800 },
      specAfterResults: { top: 1842, bottom: 2642, height: 800 },
    },
  });
  peeking.host.querySelector('[data-phb-action="run"]').emit("click");
  assert.equal(peeking.scrollCalls.length, 0);
  peeking.window.emit("touchmove");
  peeking.suiteQueue[0].worker.emitMessage({
    id: peeking.suiteQueue[0].id,
    type: "result",
    payload: {
      ...sampleReport,
      configuration: {
        ...sampleReport.configuration,
        layoutId: "classic",
        layoutName: "ClassicPow2",
        chmSkippedReason: "Classic non-bipartite Chm01 rejects literal key 0.",
      },
      chmTable: null,
      compactPilotTable: {
        numberOfKeys: 31016,
        keyBits: 32,
        numberOfParts: 1,
        bucketsPerPart: 8616,
        slotsPerPart: 31388,
        remapCount: 372,
        tableBytes: 10104,
        bitsPerKey: 2.61,
      },
      results: sampleReport.results.filter((r) => r.family !== "perfecthash_chm"),
    },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(peeking.scrollCalls.length, 0);
  const metaSpan = peeking.host.innerHTML.match(
    /<span class="ph-bench-results-meta-title">[\s\S]*?<\/span>/
  )?.[0];
  assert.ok(metaSpan);
  assert.match(metaSpan, /CompactPilot \+ Baselines \(Chm01 skipped\)/);
  assert.doesNotMatch(metaSpan, /ClassicPow2/);

  // 5. Pinch-zoomed visualViewport bounds trigger progress reveal even when inside layout innerHeight,
  //    and non-cancel worker errors keep the controls visible instead of top-aligning #phb-error.
  const zoomed = await mountDemo({
    compact: true,
    visualViewport: { offsetTop: 0, height: 330 },
    rects: {
      actions: { top: 140, bottom: 184 },
      progress: { top: 210, bottom: 320, height: 110 },
      error: { top: 210, bottom: 280, height: 70 },
    },
  });
  zoomed.host.querySelector('[data-phb-action="run"]').emit("click");
  assert.equal(zoomed.scrollCalls.length, 1);
  assert.ok(zoomed.scrollCalls[0].top > 0);
  zoomed.suiteQueue[0].worker.emitMessage({
    id: zoomed.suiteQueue[0].id,
    type: "error",
    payload: { message: "Out of WebAssembly memory" },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.match(zoomed.host.innerHTML, /Out of WebAssembly memory/);
  assert.equal(zoomed.scrollCalls.length, 1);

  // 6. Full 6-hash sweep (?suite=hash_sweep) runs all 6 worker requests, advances cumulative
  //    progress, and places combined sweep results ahead of #phb-spec-pane without stale misfires.
  const sweep = await mountDemo({ compact: true, query: "?suite=hash_sweep" });
  sweep.host.querySelector('[data-phb-action="run"]').emit("click");
  for (let i = 0; i < wasmSdk.HASH_CATALOG.length; i++) {
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(sweep.suiteQueue.length, i + 1);
    const req = sweep.suiteQueue[i];
    const h = wasmSdk.HASH_CATALOG[i];
    req.worker.emitMessage({
      id: req.id,
      type: "progress",
      payload: { phase: "measure", percent: 50, detail: "Measuring..." },
    });
    req.worker.emitMessage({
      id: req.id,
      type: "result",
      payload: {
        ...sampleReport,
        configuration: {
          ...sampleReport.configuration,
          hashFunctionId: h.id,
          hashFunctionName: h.name,
        },
        chmTable: {
          ...sampleReport.chmTable,
          hashName: h.name,
        },
      },
    });
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.ok(
    sweep.host.innerHTML.indexOf('id="phb-results"') <
      sweep.host.innerHTML.indexOf('id="phb-spec-pane"')
  );
  assert.match(sweep.host.innerHTML, /6-Hash Sweep/);
  assert.equal(sweep.liveNodes.stale.hidden, true);

  // 7. Cancelling an in-flight run does not scroll away from the controls, and
  //    prefers-reduced-motion switches reveal scrolling to "instant".
  const reduced = await mountDemo({ compact: true, reducedMotion: true });
  reduced.host.querySelector('[data-phb-action="run"]').emit("click");
  assert.equal(reduced.scrollCalls.length, 1);
  assert.equal(reduced.scrollCalls[0].behavior, "instant");
  reduced.host.querySelector('[data-phb-action="cancel"]').emit("click");
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(reduced.scrollCalls.length, 1);

  // 6. Desktop 2-column viewports place #phb-spec-pane before #phb-run-output for
  //    natural keyboard focus order, re-order dynamically across breakpoint changes
  //    while preserving focus, and skip unnecessary scrolling when already visible.
  const desktop = await mountDemo({
    compact: false,
    rects: {
      progress: { top: 480, bottom: 545 },
      results: { top: 480, bottom: 1180 },
    },
  });
  assert.deepEqual(
    desktop.splitChildren.map((n) => n.id),
    ["phb-spec-pane", "phb-run-output"]
  );
  const focusedChild = desktop.splitChildren[1];
  let refocusedWith = null;
  focusedChild.focus = (opts) => {
    refocusedWith = opts;
    desktop.document.activeElement = focusedChild;
  };
  desktop.document.activeElement = focusedChild;
  desktop.host.contains = (el) => el === focusedChild;
  desktop.setCompact(true);
  assert.deepEqual(
    desktop.splitChildren.map((n) => n.id),
    ["phb-run-output", "phb-spec-pane"]
  );
  assert.equal(refocusedWith?.preventScroll, true);
  assert.equal(desktop.document.activeElement, focusedChild);
  desktop.document.activeElement = null;
  desktop.setCompact(false);
  assert.deepEqual(
    desktop.splitChildren.map((n) => n.id),
    ["phb-spec-pane", "phb-run-output"]
  );

  desktop.host.querySelector('[data-phb-action="run"]').emit("click");
  assert.equal(desktop.scrollCalls.length, 0);
  desktop.suiteQueue[0].worker.emitMessage({
    id: desktop.suiteQueue[0].id,
    type: "result",
    payload: sampleReport,
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(desktop.scrollCalls.length, 0);

  // 8. Official /benchmarks/ Fleet Dot-Strip ranks untied, tied, #1 podium, and 100K
  //    CompactPilot runs accurately, updates in place on late data.json fetch, and
  //    renders both top and bottom Submit Results triggers.
  const officialData = JSON.parse(
    readFileSync(
      new URL("../../docs/guide/benchmarks/data.json", import.meta.url),
      "utf8"
    )
  );
  const officialCount = officialData.leaderboard.length;
  assert.ok(officialCount >= 20);

  // 8a. Untied mid-pack run (0.78 ns/key) + both top and bottom Submit Results buttons
  //     independently open the submission dialog.
  const fleetDemo = await mountDemo({ compact: true, benchmarksData: officialData });
  fleetDemo.host.querySelector('[data-phb-action="run"]').emit("click");
  fleetDemo.suiteQueue[0].worker.emitMessage({
    id: fleetDemo.suiteQueue[0].id,
    type: "result",
    payload: sampleReport,
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(fleetDemo.liveNodes.submitBtns.length, 2);
  assert.equal(fleetDemo.openedDialogs.length, 0);
  fleetDemo.liveNodes.submitBtns[0].emit("click");
  assert.equal(fleetDemo.openedDialogs.length, 1);
  assert.equal(fleetDemo.openedDialogs[0].open, true);
  fleetDemo.liveNodes.submitBtns[1].emit("click");
  assert.equal(fleetDemo.openedDialogs.length, 2);
  assert.equal(fleetDemo.openedDialogs[1].open, true);
  assert.match(fleetDemo.host.innerHTML, /class="ph-bench-meta-submit-btn"[^>]*data-phb-action="submit"/);
  assert.match(fleetDemo.host.innerHTML, /id="phb-fleet-strip"/);
  assert.match(fleetDemo.host.innerHTML, new RegExp(`Comes in at #\\d+<\\/span>[\\s\\S]*?of ${officialCount + 1}`));
  assert.equal(
    (fleetDemo.host.innerHTML.match(/class="ph-bench-fleet-dot(?:\s|")/g) || []).length,
    officialCount
  );
  assert.equal(
    (fleetDemo.host.innerHTML.match(/class="ph-bench-fleet-pin(?:\s|")/g) || []).length,
    1
  );

  // 8b. Tied run matching an official entry's 0.01 ns toFixed(2) display precision,
  //     plus half-cent IEEE-754 boundary check (0.615 -> "0.61", not tied with 0.62).
  const tieTarget = officialData.leaderboard.find((r) => Number(r.best_ns.toFixed(2)) === 0.68) ||
    officialData.leaderboard[5];
  const tieNs = Number(tieTarget.best_ns.toFixed(2));
  const expectedTiePos =
    officialData.leaderboard.filter((r) => Number(r.best_ns.toFixed(2)) < tieNs).length + 1;
  fleetDemo.host.querySelector('[data-phb-action="run"]').emit("click");
  fleetDemo.suiteQueue[1].worker.emitMessage({
    id: fleetDemo.suiteQueue[1].id,
    type: "result",
    payload: {
      ...sampleReport,
      results: sampleReport.results.map((r) =>
        r.id === "rawdog_wasm_simd128"
          ? { ...r, throughput: { ...r.throughput, medianNsPerKey: tieNs, minNsPerKey: tieNs } }
          : r
      ),
    },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.match(fleetDemo.host.innerHTML, new RegExp(`Comes in tied at #${expectedTiePos}`));
  assert.match(fleetDemo.host.innerHTML, new RegExp(`of ${officialCount} · tied with <strong>`));
  assert.ok(fleetDemo.host.innerHTML.includes("ph-bench-fleet-dot-tie"));
  assert.ok(fleetDemo.host.innerHTML.includes("ph-bench-fleet-pin-tie"));

  // Single-OS tie for a multi-OS CPU model preserves the OS label (e.g. NVIDIA Grace (Linux) at 0.66 ns).
  const graceLinux = officialData.leaderboard.find(
    (r) => /Grace/i.test(r.cpu_model) && r.os === "Linux"
  );
  if (graceLinux) {
    const graceNs = Number(graceLinux.best_ns.toFixed(2));
    fleetDemo.host.querySelector('[data-phb-action="run"]').emit("click");
    const graceTieRun = fleetDemo.suiteQueue[fleetDemo.suiteQueue.length - 1];
    graceTieRun.worker.emitMessage({
      id: graceTieRun.id,
      type: "result",
      payload: {
        ...sampleReport,
        results: sampleReport.results.map((r) =>
          r.id === "rawdog_wasm_simd128"
            ? { ...r, throughput: { ...r.throughput, medianNsPerKey: graceNs, minNsPerKey: graceNs } }
            : r
        ),
      },
    });
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.match(fleetDemo.host.innerHTML, /\(Linux\)<\/strong>/);
  }

  const has061Official = officialData.leaderboard.some(
    (r) => Number(r.best_ns.toFixed(2)) === 0.61
  );
  const has062Official = officialData.leaderboard.some(
    (r) => Number(r.best_ns.toFixed(2)) === 0.62
  );
  if (!has061Official && has062Official) {
    fleetDemo.host.querySelector('[data-phb-action="run"]').emit("click");
    const halfCentRun = fleetDemo.suiteQueue[fleetDemo.suiteQueue.length - 1];
    halfCentRun.worker.emitMessage({
      id: halfCentRun.id,
      type: "result",
      payload: {
        ...sampleReport,
        results: sampleReport.results.map((r) =>
          r.id === "rawdog_wasm_simd128"
            ? { ...r, throughput: { ...r.throughput, medianNsPerKey: 0.615, minNsPerKey: 0.615 } }
            : r
        ),
      },
    });
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.ok(!fleetDemo.host.innerHTML.includes("Comes in tied at"));
    assert.match(fleetDemo.host.innerHTML, /0\.61 ns\/key/);
  }

  // 8c. Record #1 podium run faster than the entire official leaderboard (clean aria/tooltip grammar).
  const recordNs = Math.max(0.2, Number((officialData.leaderboard[0].best_ns - 0.05).toFixed(2)));
  fleetDemo.host.querySelector('[data-phb-action="run"]').emit("click");
  const podiumRun = fleetDemo.suiteQueue[fleetDemo.suiteQueue.length - 1];
  podiumRun.worker.emitMessage({
    id: podiumRun.id,
    type: "result",
    payload: {
      ...sampleReport,
      results: sampleReport.results.map((r) =>
        r.id === "rawdog_wasm_simd128"
          ? { ...r, throughput: { ...r.throughput, medianNsPerKey: recordNs, minNsPerKey: recordNs } }
          : r
      ),
    },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.match(fleetDemo.host.innerHTML, /Comes in at #1!/);
  assert.ok(fleetDemo.host.innerHTML.includes("ph-bench-fleet-badge-podium"));
  assert.match(fleetDemo.host.innerHTML, /ranked #1 of /);
  assert.ok(!fleetDemo.host.innerHTML.includes("#1! of"));

  // 8d. 100K CompactPilot-only run preserves all 26 distinct OS/hardware platforms in scale_ladder.
  const ladder100kPlatforms = new Set(
    officialData.scalar_jit.scale_ladder
      .filter((r) => r.n_keys === 100000 && r.mode === "CompactPilot")
      .map((r) => r.platform_label)
  );
  fleetDemo.host.querySelector('[data-phb-action="run"]').emit("click");
  const pilot100kRun = fleetDemo.suiteQueue[fleetDemo.suiteQueue.length - 1];
  pilot100kRun.worker.emitMessage({
    id: pilot100kRun.id,
    type: "result",
    payload: {
      ...sampleReport,
      dataset: {
        id: "synth-100k-u64-full",
        label: "Synthetic-100K (64-bit Full-Entropy)",
        numberOfKeys: 100000,
        keyBits: 64,
        keysVerified: true,
      },
      configuration: {
        ...sampleReport.configuration,
        layoutId: "compact_pilot",
        layoutName: "CompactPilot MPHF",
      },
      chmTable: null,
      compactPilotTable: {
        numberOfKeys: 100000,
        keyBits: 64,
        numberOfParts: 4,
        bucketsPerPart: 6000,
        slotsPerPart: 25300,
        remapCount: 1200,
        tableBytes: 32512,
        bitsPerKey: 2.6,
      },
      results: [
        {
          id: "compact_pilot_wasm",
          tierCode: "CompactPilot_WASM",
          family: "perfecthash_pilot",
          label: "CompactPilot WASM (~2.6 bpk)",
          shortLabel: "CompactPilot",
          isa: "wasm32",
          tableBytes: 32512,
          bitsPerKey: 2.6,
          jitWarmUs: 0,
          jitBytes: 0,
          solveMs: 4.5,
          usedFixedSeed: false,
          driftPct: 0.9,
          checksum: 0x12345678,
          throughput: {
            minNsPerKey: 3.1,
            medianNsPerKey: 3.25,
            q1NsPerKey: 3.18,
            q3NsPerKey: 3.31,
            mkeysPerSec: 307.7,
            peakMkeysPerSec: 322.6,
            speedupVsJsMap: 4.2,
          },
          latency: null,
        },
      ],
    },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.match(fleetDemo.host.innerHTML, /\/benchmarks\/ 100K CompactPilot set/);
  assert.match(fleetDemo.host.innerHTML, /href="\.\.\/benchmarks\/#tab=scalar"/);
  assert.equal(
    (fleetDemo.host.innerHTML.match(/class="ph-bench-fleet-dot(?:\s|")/g) || []).length,
    ladder100kPlatforms.size
  );

  // 131K Chm01 run aggregates competing Chm01 AOT Native and Chm01 RawDog JIT rows per platform.
  const chm100kRows = officialData.scalar_jit.scale_ladder.filter(
    (r) => r.n_keys === 100000 && r.mode !== "CompactPilot"
  );
  const chm100kByPlat = new Map();
  for (const row of chm100kRows) {
    const list = chm100kByPlat.get(row.platform_label) || [];
    list.push(row.ns_per_key);
    chm100kByPlat.set(row.platform_label, list);
  }
  const multiTierPlat = [...chm100kByPlat.entries()].find(
    ([, list]) => list.length >= 2 && list[0] !== list[1]
  );
  assert.ok(multiTierPlat);
  const expectedMinNs = Math.min(...multiTierPlat[1]).toFixed(3);
  fleetDemo.host.querySelector('[data-phb-action="run"]').emit("click");
  const chm131kRun = fleetDemo.suiteQueue[fleetDemo.suiteQueue.length - 1];
  chm131kRun.worker.emitMessage({
    id: chm131kRun.id,
    type: "result",
    payload: {
      ...sampleReport,
      dataset: {
        id: "synth-131k-u32",
        label: "Synthetic 131,072 Keys (u32, Mobile L2 Cache)",
        numberOfKeys: 131072,
        keyBits: 32,
        keysVerified: true,
      },
    },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.match(fleetDemo.host.innerHTML, /\/benchmarks\/ 100K set/);
  assert.equal(
    (fleetDemo.host.innerHTML.match(/class="ph-bench-fleet-dot(?:\s|")/g) || []).length,
    chm100kByPlat.size
  );
  assert.ok(fleetDemo.host.innerHTML.includes(`(${expectedMinNs} ns)`));

  // 8e. Lazy fetch("../benchmarks/data.json") does NOT fire on idle mount or off-size
  //     runs, fires once on the first eligible throughput run, and populates #phb-fleet-slot in place.
  let resolveBenchmarksFetch;
  let fetchCalls = 0;
  const deferredFetch = (reqUrl) => {
    fetchCalls += 1;
    assert.match(String(reqUrl), /\/benchmarks\/data\.json$/);
    return new Promise((resolve) => {
      resolveBenchmarksFetch = resolve;
    });
  };
  const lateDemo = await mountDemo({ compact: true, fetchImpl: deferredFetch });
  assert.equal(fetchCalls, 0);
  lateDemo.host.querySelector('[data-phb-action="run"]').emit("click");
  lateDemo.suiteQueue[0].worker.emitMessage({
    id: lateDemo.suiteQueue[0].id,
    type: "result",
    payload: {
      ...sampleReport,
      dataset: {
        id: "synth-4k-u32",
        label: "Synthetic 4,096 Keys (u32, L1 Cache Resident)",
        numberOfKeys: 4096,
        keyBits: 32,
        keysVerified: true,
      },
    },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(fetchCalls, 0);

  lateDemo.host.querySelector('[data-phb-action="run"]').emit("click");
  lateDemo.suiteQueue[1].worker.emitMessage({
    id: lateDemo.suiteQueue[1].id,
    type: "result",
    payload: sampleReport,
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(fetchCalls, 1);
  assert.equal(lateDemo.liveNodes.fleetSlot.innerHTML, "");
  // Simulate reader scrolled down past #phb-results into #phb-spec-pane when late fetch arrives;
  // inserting #phb-fleet-strip (+136px) restores the reader's #phb-spec-pane scroll anchor.
  lateDemo.host.querySelector("#phb-results").getBoundingClientRect = () => ({
    top: -1200,
    bottom: 80,
  });
  lateDemo.setSpecRect({ top: 140, bottom: 940, height: 800 });
  Object.defineProperty(lateDemo.liveNodes.fleetSlot, "innerHTML", {
    get() {
      return this._val || "";
    },
    set(v) {
      this._val = v;
      if (v) {
        lateDemo.setSpecRect({ top: 276, bottom: 1076, height: 800 });
      }
    },
  });
  const scrollsBeforeLate = lateDemo.scrollCalls.length;
  resolveBenchmarksFetch({ ok: true, json: async () => officialData });
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.match(lateDemo.liveNodes.fleetSlot.innerHTML, /id="phb-fleet-strip"/);
  assert.match(lateDemo.liveNodes.fleetSlot.innerHTML, /Comes in at #/);
  assert.equal(lateDemo.scrollCalls.length, scrollsBeforeLate + 1);
  assert.equal(lateDemo.scrollCalls[lateDemo.scrollCalls.length - 1].top, 136);
  assert.equal(lateDemo.scrollCalls[lateDemo.scrollCalls.length - 1].behavior, "instant");

  // One-shot failure latch: offline / 404 fetch does not spam repeated requests on subsequent runs.
  let failFetchCalls = 0;
  const offlineDemo = await mountDemo({
    compact: true,
    fetchImpl: async () => {
      failFetchCalls += 1;
      return { ok: false, status: 404 };
    },
  });
  for (let i = 0; i < 2; i++) {
    offlineDemo.host.querySelector('[data-phb-action="run"]').emit("click");
    offlineDemo.suiteQueue[i].worker.emitMessage({
      id: offlineDemo.suiteQueue[i].id,
      type: "result",
      payload: sampleReport,
    });
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  assert.equal(failFetchCalls, 1);

  // 8f. Off-size runs (e.g. L1-resident 4,096 keys, >2x away from 31K) omit the
  //     fleet ranking bar rather than comparing against a mismatched cache footprint,
  //     while keeping the top Submit Results button available.
  fleetDemo.host.querySelector('[data-phb-action="run"]').emit("click");
  const offSizeRun = fleetDemo.suiteQueue[fleetDemo.suiteQueue.length - 1];
  offSizeRun.worker.emitMessage({
    id: offSizeRun.id,
    type: "result",
    payload: {
      ...sampleReport,
      dataset: {
        id: "synth-4k-u32",
        label: "Synthetic 4,096 Keys (u32, L1 Cache Resident)",
        numberOfKeys: 4096,
        keyBits: 32,
        keysVerified: true,
      },
    },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.ok(!fleetDemo.host.innerHTML.includes('id="phb-fleet-strip"'));
  assert.equal(fleetDemo.liveNodes.submitBtns.length, 2);

  // 8g. Mixed Chm01 + CompactPilot runs match the winning family against its own cohort,
  //     and fall back to CompactPilot at 1M keys where scale_ladder only has CompactPilot.
  fleetDemo.host.querySelector('[data-phb-action="run"]').emit("click");
  const mixedPilotWinsRun = fleetDemo.suiteQueue[fleetDemo.suiteQueue.length - 1];
  mixedPilotWinsRun.worker.emitMessage({
    id: mixedPilotWinsRun.id,
    type: "result",
    payload: {
      ...sampleReport,
      results: [
        {
          id: "compact_pilot_wasm",
          tierCode: "CompactPilot_WASM",
          family: "perfecthash_pilot",
          label: "CompactPilot WASM (~2.6 bpk)",
          shortLabel: "CompactPilot",
          isa: "wasm32",
          tableBytes: 9824,
          bitsPerKey: 2.53,
          jitWarmUs: 0,
          jitBytes: 0,
          solveMs: 2.1,
          usedFixedSeed: false,
          driftPct: 0.8,
          checksum: 0x12345678,
          throughput: {
            minNsPerKey: 1.85,
            medianNsPerKey: 1.9,
            q1NsPerKey: 1.88,
            q3NsPerKey: 1.94,
            mkeysPerSec: 526.3,
            peakMkeysPerSec: 540.5,
            speedupVsJsMap: 6.0,
          },
          latency: null,
        },
        {
          ...sampleReport.results[1],
          throughput: {
            ...sampleReport.results[1].throughput,
            minNsPerKey: 2.4,
            medianNsPerKey: 2.5,
          },
        },
      ],
    },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.match(fleetDemo.host.innerHTML, /\/benchmarks\/ 31K CompactPilot set/);

  fleetDemo.host.querySelector('[data-phb-action="run"]').emit("click");
  const mixed524kRun = fleetDemo.suiteQueue[fleetDemo.suiteQueue.length - 1];
  mixed524kRun.worker.emitMessage({
    id: mixed524kRun.id,
    type: "result",
    payload: {
      ...sampleReport,
      dataset: {
        id: "synth-524k-u32",
        label: "Synthetic 524,288 Keys (u32, Mobile SLC / LLC)",
        numberOfKeys: 524288,
        keyBits: 32,
        keysVerified: true,
      },
      results: [
        ...sampleReport.results,
        {
          id: "compact_pilot_wasm",
          tierCode: "CompactPilot_WASM",
          family: "perfecthash_pilot",
          label: "CompactPilot WASM (~2.6 bpk)",
          shortLabel: "CompactPilot",
          isa: "wasm32",
          tableBytes: 170392,
          bitsPerKey: 2.6,
          jitWarmUs: 0,
          jitBytes: 0,
          solveMs: 14.2,
          usedFixedSeed: false,
          driftPct: 1.0,
          checksum: 0x12345678,
          throughput: {
            minNsPerKey: 4.1,
            medianNsPerKey: 4.2,
            q1NsPerKey: 4.15,
            q3NsPerKey: 4.28,
            mkeysPerSec: 238.1,
            peakMkeysPerSec: 243.9,
            speedupVsJsMap: 5.5,
          },
          latency: null,
        },
      ],
    },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.match(fleetDemo.host.innerHTML, /\/benchmarks\/ 1M CompactPilot set/);
});
