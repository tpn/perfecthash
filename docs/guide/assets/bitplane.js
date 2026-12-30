// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
(() => {
  const root = document.documentElement;
  const key = "ph-calm-mode";
  let saved;
  try { saved = localStorage.getItem(key); } catch { /* Storage is optional. */ }
  function updateCalmTooltip(on, btn = document.querySelector(".ph-calm-toggle")) {
    if (!btn) return;
    btn.setAttribute("aria-pressed", String(on));
    const tip = on
      ? "Visual effects: off (Calm mode) — click to enable animated aurora background"
      : "Visual effects: on (animated aurora background) — click to disable (Calm mode)";
    btn.title = tip;
    btn.setAttribute("aria-label", tip);
  }
  function setCalm(on) {
    root.classList.toggle("ph-calm", on);
    root.dataset.phCalm = String(on);
    updateCalmTooltip(on);
    document.querySelector(".ph-optics")?.removeAttribute("style");
  }
  // Default to Calm mode (animated aurora background off) unless explicitly enabled.
  setCalm(saved !== "false");

  const latoKey = "ph-prose-lato";
  let savedLato, legacySerif;
  try {
    savedLato = localStorage.getItem(latoKey);
    legacySerif = localStorage.getItem("ph-body-serif");
  } catch { /* optional */ }
  function updateProseTooltip(on) {
    const btn = document.querySelector(".ph-serif-toggle");
    if (!btn) return;
    btn.setAttribute("aria-pressed", String(on));
    const tip = on
      ? "Prose font: Lato Light (300) — click to switch to Inter (400)"
      : "Prose font: Inter (400) — click to switch to Lato Light (300)";
    btn.title = tip;
    btn.setAttribute("aria-label", tip);
  }
  function setLato(on) {
    root.classList.toggle("ph-lato", on);
    root.dataset.phLato = String(on);
    updateProseTooltip(on);
  }
  setLato(savedLato == null ? legacySerif !== "false" : savedLato === "true");

  // Set the preference before first paint, then enhance Quarto's controls.
  document.addEventListener("DOMContentLoaded", () => {
    document.querySelector(".navbar-brand-logo")?.setAttribute("aria-label", "PerfectHash home");
    const theme = document.querySelector(".quarto-color-scheme-toggle");
    const calm = document.createElement("button");
    calm.className = "ph-calm-toggle";
    calm.type = "button";
    calm.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
        stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M2 8C6 8 6 4 10 4s4 4 8 4q2 0 4-2M2 14c4 0 4-4 8-4s4 4 8 4q2 0 4-2M2 20c4 0 4-4 8-4s4 4 8 4q2 0 4-2"/>
      <path class="ph-still" d="M3 3l18 18"/>
    </svg>`;
    calm.addEventListener("click", () => {
      saved = String(!root.classList.contains("ph-calm"));
      setCalm(saved === "true");
      try { localStorage.setItem(key, saved); } catch { /* Keep the tab setting. */ }
    });
    const serifBtn = document.createElement("button");
    serifBtn.className = "ph-serif-toggle";
    serifBtn.type = "button";
    serifBtn.innerHTML = `<span style="font-family:'Lato',sans-serif;font-size:16.5px;font-weight:300;line-height:1;letter-spacing:-0.02em;-webkit-font-smoothing:antialiased">Aa</span>`;
    serifBtn.addEventListener("click", () => {
      savedLato = String(!root.classList.contains("ph-lato"));
      setLato(savedLato === "true");
      try { localStorage.setItem(latoKey, savedLato); } catch { /* optional */ }
    });
    if (theme) {
      theme.before(serifBtn, calm);
      updateCalmTooltip(root.classList.contains("ph-calm"), calm);
      updateProseTooltip(root.classList.contains("ph-lato"));
    }

    // Move the actual links so mobile, compact and wide views share one tab order.
    const links = document.querySelector("#navbarCollapse > ul");
    if (links) {
      const items = [...links.children];
      const more = document.createElement("li");
      more.className = "nav-item dropdown";
      more.innerHTML = `<button type="button" class="nav-link dropdown-toggle"
        data-bs-toggle="dropdown" aria-expanded="false">More</button>
        <ul class="dropdown-menu"></ul>`;
      const menu = more.lastElementChild;
      const compact = matchMedia("(min-width: 992px) and (max-width: 1259px)");
      const narrow = matchMedia("(max-width: 1099px)");
      function layout() {
        const limit = compact.matches ? (narrow.matches ? 5 : 7) : items.length;
        items.forEach((item, i) => {
          item.firstElementChild.classList.toggle("nav-link", i < limit);
          item.firstElementChild.classList.toggle("dropdown-item", i >= limit);
          (i < limit ? links : menu).append(item);
        });
        if (menu.childElementCount) links.append(more);
        else more.remove();
      }
      compact.addEventListener("change", layout);
      narrow.addEventListener("change", layout);
      layout();
    }

    const art = document.querySelector(".ph-optics");
    if (!art) return;
    new IntersectionObserver(([entry]) => {
      art.classList.toggle("in-frame", entry.isIntersecting);
    }).observe(art);
    art.addEventListener("pointermove", (event) => {
      if (event.pointerType === "touch" || root.classList.contains("ph-calm")) return;
      const rect = art.getBoundingClientRect();
      art.style.setProperty("--dx", 18 * ((event.clientX - rect.left) / rect.width - 0.5) + "px");
      art.style.setProperty("--dy", 12 * ((event.clientY - rect.top) / rect.height - 0.5) + "px");
    });
    art.addEventListener("pointerleave", () => art.removeAttribute("style"));
  });
})();
