// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Bookmarkable Quarto tabsets and declarative guide filters.

(function () {
  "use strict";

  const languages = new Set(["c", "cpp", "cuda", "python", "cli", "wasm", "rust"]);

  function slug(text) {
    return text.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  }

  function slugifyTabLabel(label) {
    const text = label.trim().toLowerCase().replace(/\s+/g, " ");
    if (/^cuda\b/.test(text)) return "cuda";
    if (/^(header-only )?(c\+\+|cpp)/.test(text)) return "cpp";
    if (/^c($|[ (/])/.test(text)) return "c";
    if (/^python\b/.test(text)) return "python";
    if (/^(cli|ph cli|native c cli|perfecthashcreate)\b/.test(text)) return "cli";
    if (/^(webassembly|wasm)\b/.test(text)) return "wasm";
    if (/^rust\b/.test(text)) return "rust";
    return slug(text);
  }

  // A delayed search update can follow a tab click or fragment change.
  function replaceParams(edit) {
    const url = new URL(window.location.href);
    edit(url.searchParams);
    if (url.href !== window.location.href) {
      window.history.replaceState(window.history.state, "", url.href);
    }
  }

  function readTabset(root) {
    const group = root.getAttribute("data-tab-group");
    const panes = root.querySelectorAll(":scope > .tab-content > .tab-pane");
    const tabs = Array.from(root.querySelectorAll('.nav-tabs [role="tab"]'))
      .filter((tab) => tab.closest(".panel-tabset") === root)
      .map((tab, index) => {
        const id = tab.getAttribute("aria-controls") ||
          (tab.getAttribute("data-bs-target") || tab.getAttribute("href") || "").slice(1);
        const name = slugifyTabLabel(tab.textContent);
        return { tab, name, pane: document.getElementById(id) || panes[index] };
      });
    // Two C variants can occur together. Keep the family for cross-tabset
    // synchronization and the full label for the local selection.
    for (const choice of tabs) {
      const duplicate = tabs.some((other) => other !== choice && other.name === choice.name);
      choice.key = duplicate ? slug(choice.tab.textContent) : choice.name;
    }
    const initial = tabs.find(({ tab }) => tab.classList.contains("active")) || tabs[0];
    return { group, tabs, initial };
  }

  function matchingTab(set, key) {
    return set.tabs.find((t) => t.key === key) || set.tabs.find((t) => t.name === key);
  }

  function activate(set, choice) {
    if (window.bootstrap?.Tab && choice.tab.hasAttribute("data-bs-toggle")) {
      window.bootstrap.Tab.getOrCreateInstance(choice.tab).show();
      return;
    }
    for (const { tab, pane } of set.tabs) {
      const active = tab === choice.tab;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.setAttribute("tabindex", active ? "0" : "-1");
      pane?.classList.toggle("active", active);
      pane?.classList.toggle("show", active);
    }
  }

  function setupTabs() {
    const sets = Array.from(document.querySelectorAll(".panel-tabset"), readTabset)
      .filter((set) => set.tabs.length);
    // Reserve t0, t1, ... for independent tabsets first. A shared set only
    // needs its own parameter when the group cannot express its selection.
    let index = 0;
    for (const set of sets) {
      if (!set.group && set.tabs.some((t) => !languages.has(t.name))) {
        set.param = "t" + index++;
      }
    }
    for (const set of sets) set.param ??= "t" + index++;

    // Bootstrap fires shown.bs.tab for keyboard navigation as well as for
    // programmatic changes. Do not treat a synchronized peer as a new click.
    let syncing = false;
    function choose(set, choice) {
      if (syncing) return;
      const top = choice.tab.getBoundingClientRect().top;
      const shared = set.group || languages.has(choice.name);
      syncing = true;
      replaceParams((params) => {
        if (set.group) {
          const prefix = set.group + ":";
          for (const value of params.getAll("tab")) {
            if (value.startsWith(prefix)) params.delete("tab", value);
          }
          params.append("tab", prefix + choice.key);
        } else if (shared) {
          params.set("lang", choice.name);
        }

        const sharedKey = set.group ? choice.key : choice.name;
        for (const peer of sets) {
          if (peer !== set && (!shared || peer.group !== set.group)) continue;
          const match = peer === set ? choice :
            matchingTab(peer, choice.key) || matchingTab(peer, choice.name);
          if (match) activate(peer, match);
          // If a C/Python tabset lacks Rust, retain its previous choice.
          const actual = match || peer.tabs.find((t) => t.tab.classList.contains("active"));
          const implied = matchingTab(peer, sharedKey) || peer.initial;
          if (shared && actual === implied) params.delete(peer.param);
          else if (actual) params.set(peer.param, actual.key);
        }
      });
      syncing = false;
      const delta = choice.tab.getBoundingClientRect().top - top;
      if (delta) window.scrollBy({ top: delta, behavior: "instant" });
    }

    for (const set of sets) {
      for (const choice of set.tabs) {
        choice.tab.addEventListener("shown.bs.tab", () => choose(set, choice));
        choice.tab.addEventListener("click", (event) => {
          event.preventDefault();
          choose(set, choice);
        });
      }
    }

    return (params, target) => {
      syncing = true;
      for (const set of sets) {
        const prefix = set.group + ":";
        const shared = set.group
          ? params.getAll("tab").find((v) => v.startsWith(prefix))?.slice(prefix.length)
          : params.get("lang");
        const anchored = target && set.tabs.find((t) => t.pane?.contains(target));
        const match = matchingTab(set, params.get(set.param)) || matchingTab(set, shared);
        activate(set, match || anchored || set.initial);
      }
      syncing = false;
    };
  }

  function setupFilter(root) {
    const query = root.querySelector("[data-ph-filter-query]");
    const count = root.querySelector("[data-ph-filter-count]");
    const selects = root.querySelectorAll("[data-ph-filter-field]");
    const buttons = root.querySelectorAll("[data-ph-filter-btn]");
    const fields = new Map();
    for (const select of selects) fields.set(select.dataset.phFilterField, "");
    for (const button of buttons) fields.set(button.dataset.phFilterBtn, "");
    const items = Array.from(root.querySelectorAll("[data-ph-filter-item]"), (item) => ({
      item,
      text: [item.id, item.dataset.search, item.textContent].join(" ").toLowerCase(),
    }));
    count?.setAttribute("aria-live", "polite");
    let timer;

    function value(raw) {
      return !raw || raw.toLowerCase() === "all" ? "" : raw;
    }

    function apply() {
      const words = (query?.value || "").toLowerCase().trim().split(/\s+/);
      const active = Array.from(fields).filter(([, selected]) => selected);
      let visible = 0;
      for (const { item, text } of items) {
        item.hidden = !words.every((word) => text.includes(word)) ||
          active.some(([key, selected]) => item.getAttribute("data-" + key) !== selected);
        if (!item.hidden) visible++;
      }
      if (count) count.textContent = visible + " of " + items.length;
      for (const button of buttons) {
        const pressed = fields.get(button.dataset.phFilterBtn) === value(button.dataset.phFilterVal);
        button.classList.toggle("active", pressed);
        button.setAttribute("aria-pressed", String(pressed));
      }
      for (const select of selects) {
        const selected = fields.get(select.dataset.phFilterField);
        const option = Array.from(select.options).find((o) => value(o.value) === selected);
        if (option) select.value = option.value;
      }
    }

    function save() {
      replaceParams((params) => {
        function put(key, selected) {
          if (selected) params.set(key, selected);
          else params.delete(key);
        }
        if (query) put("q", query.value.trim());
        fields.forEach((selected, key) => put(key, selected));
      });
    }

    function update() {
      apply();
      clearTimeout(timer);
      timer = setTimeout(save, 150);
    }

    query?.addEventListener("input", update);
    for (const select of selects) {
      select.addEventListener("change", () => {
        fields.set(select.dataset.phFilterField, value(select.value));
        update();
      });
    }
    for (const button of buttons) {
      button.addEventListener("click", (event) => {
        event.preventDefault();
        const key = button.dataset.phFilterBtn;
        const next = value(button.dataset.phFilterVal);
        fields.set(key, next === fields.get(key) ? "" : next);
        update();
      });
    }

    return (params, target) => {
      clearTimeout(timer);
      if (query) query.value = params.get("q") || "";
      for (const key of fields.keys()) fields.set(key, value(params.get(key)));
      apply();

      const row = target?.closest("[data-ph-filter-item]");
      if (row?.hidden && root.contains(row)) {
        if (query) query.value = "";
        for (const key of fields.keys()) fields.set(key, "");
        apply();
        save();
      }
    };
  }

  function revealTarget(target) {
    // An explicit tab selection can coexist with a fragment from an older
    // view. Only scroll if that tab is now visible.
    if (target.closest(".tab-pane:not(.active)")) return;
    for (let el = target; el; el = el.parentElement) {
      if (el.tagName === "DETAILS") el.open = true;
    }
    // Quarto adds a negative-margin pseudo-element to targeted sections.
    // Measure the heading itself once the navbar and fonts have settled.
    const header = document.getElementById("quarto-header");
    const heading = target.tagName === "SECTION" &&
      target.querySelector(":scope > :is(h1, h2, h3, h4, h5, h6)");
    const anchor = heading || target;
    function scroll() {
      anchor.scrollIntoView({ block: "start", behavior: "instant" });
      if (header) {
        const top = anchor.getBoundingClientRect().top - header.getBoundingClientRect().bottom - 8;
        window.scrollBy({ top, behavior: "instant" });
      }
    }
    if (header && document.fonts) {
      document.fonts.ready.then(() => window.requestAnimationFrame(scroll));
    } else {
      window.requestAnimationFrame(scroll);
    }
  }

  function init() {
    const restoreTabs = setupTabs();
    const filters = Array.from(document.querySelectorAll("[data-ph-filter-root]"), setupFilter);
    // Quarto's site-search script strips ?q= from location.href during boot.
    // Recover an initial ?q= from the Navigation Timing entry on filter pages.
    if (filters.length && typeof performance !== "undefined" && performance.getEntriesByType) {
      try {
        const nav = performance.getEntriesByType("navigation")[0];
        const initialQ = nav && nav.name ? new URL(nav.name).searchParams.get("q") : null;
        const currentUrl = new URL(window.location.href);
        if (initialQ && !currentUrl.searchParams.has("q")) {
          currentUrl.searchParams.set("q", initialQ);
          window.history.replaceState(window.history.state, "", currentUrl.href);
        }
      } catch {
        // Ignore non-standard navigation entries in synthetic test harnesses.
      }
    }
    function restore() {
      const url = new URL(window.location.href);
      let target;
      if (url.hash) {
        try {
          const id = decodeURIComponent(url.hash.slice(1));
          target = document.getElementById(id);
          if (!target && /^0x[0-9a-f]{8}$/i.test(id)) {
            target = document.getElementById(id.toLowerCase()) ||
              document.getElementById("0x" + id.slice(2).toUpperCase());
          }
        } catch {
          // A malformed fragment must not prevent query restoration.
        }
      }
      restoreTabs(url.searchParams, target);
      for (const filter of filters) filter(url.searchParams, target);
      if (target?.closest(".tab-pane, [data-ph-filter-item]")) {
        revealTarget(target);
      }
    }
    restore();
    window.addEventListener("popstate", restore);
    window.addEventListener("hashchange", restore);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
