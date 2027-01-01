// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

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
