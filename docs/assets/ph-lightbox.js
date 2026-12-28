// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Accessible high-resolution modal image lightbox for PerfectHash blog & guide
// figures (supports Markdown figures and raw HTML <figure> galleries, keyboard
// Esc / ArrowLeft / ArrowRight navigation, and Fit vs. 1:1 native pixel zoom).

(function () {
  "use strict";

  if (globalThis.PerfectHashLightbox?.init) return;

  const SELECTOR = [
    "img[data-ph-lightbox]",
    ".ph-blind-figure img",
    ".ph-blog-lightbox img",
  ].join(", ");

  let dialog = null;
  let stageEl = null;
  let imgEl = null;
  let captionEl = null;
  let counterEl = null;
  let dimsEl = null;
  let zoomBtn = null;
  let rawLink = null;
  let prevBtn = null;
  let nextBtn = null;
  let items = [];
  let currentIndex = 0;
  let zoomed = false;
  let returnFocusEl = null;

  function isBlogArticlePage() {
    const path = window.location.pathname || "";
    if (!/\/blog\/.+/.test(path)) return false;
    return !document.querySelector(".quarto-listing");
  }

  function collectImages() {
    const seen = new Set();
    const list = [];

    const candidates = Array.from(document.querySelectorAll(SELECTOR));
    if (isBlogArticlePage()) {
      const mainImgs = document.querySelectorAll(
        "main.content figure img, main.content .quarto-figure img, main.content p > img"
      );
      for (const el of mainImgs) {
        candidates.push(el);
      }
    }

    for (const img of candidates) {
      if (!(img instanceof HTMLImageElement)) continue;
      if (seen.has(img)) continue;
      if (img.dataset.phLightbox === "false") continue;
      if (img.closest("a[href]")) continue;
      if (img.closest("dialog")) continue;
      seen.add(img);
      list.push(img);
    }
    return list;
  }

  function extractCaptionHtml(img) {
    const explicit = img.getAttribute("data-ph-caption");
    if (explicit) return explicit;
    const figure = img.closest("figure, .quarto-figure");
    if (figure) {
      const cap = figure.querySelector("figcaption, .figure-caption");
      if (cap && cap.innerHTML.trim()) {
        return cap.innerHTML.trim();
      }
    }
    const alt = img.getAttribute("alt") || "";
    return alt
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function setZoom(nextZoom) {
    zoomed = Boolean(nextZoom);
    if (!dialog || !zoomBtn) return;
    dialog.classList.toggle("is-zoomed", zoomed);
    zoomBtn.setAttribute("aria-pressed", zoomed ? "true" : "false");
    zoomBtn.textContent = zoomed ? "Fit to Screen" : "1:1 Actual Pixels";
    if (!zoomed && stageEl) {
      stageEl.scrollTop = 0;
      stageEl.scrollLeft = 0;
    }
  }

  function updateDimensionsBadge() {
    if (!dimsEl || !imgEl) return;
    if (imgEl.naturalWidth > 0 && imgEl.naturalHeight > 0) {
      dimsEl.textContent = `${imgEl.naturalWidth} × ${imgEl.naturalHeight} px`;
      dimsEl.hidden = false;
    } else {
      dimsEl.textContent = "";
      dimsEl.hidden = true;
    }
  }

  function ensureDialog() {
    if (dialog) return dialog;

    dialog = document.createElement("dialog");
    dialog.className = "ph-lightbox-dialog";
    dialog.setAttribute("aria-label", "High-resolution image viewer");
    dialog.innerHTML = `
      <div class="ph-lightbox-shell">
        <header class="ph-lightbox-toolbar">
          <div class="ph-lightbox-meta">
            <span class="ph-lightbox-counter" data-ph-lb-counter></span>
            <span class="ph-lightbox-dims" data-ph-lb-dims hidden></span>
          </div>
          <div class="ph-lightbox-actions">
            <button type="button" class="ph-lightbox-btn" data-ph-lb-zoom aria-pressed="false">1:1 Actual Pixels</button>
            <a class="ph-lightbox-btn" data-ph-lb-raw target="_blank" rel="noopener">Open Raw</a>
            <button type="button" class="ph-lightbox-btn ph-lightbox-close" data-ph-lb-close aria-label="Close image viewer">Close ✕</button>
          </div>
        </header>
        <div class="ph-lightbox-stage" data-ph-lb-stage>
          <button type="button" class="ph-lightbox-nav ph-lightbox-prev" data-ph-lb-prev aria-label="Previous image">‹</button>
          <img class="ph-lightbox-img" data-ph-lb-img alt="" />
          <button type="button" class="ph-lightbox-nav ph-lightbox-next" data-ph-lb-next aria-label="Next image">›</button>
        </div>
        <footer class="ph-lightbox-caption" data-ph-lb-caption></footer>
      </div>
    `;

    document.body.appendChild(dialog);

    stageEl = dialog.querySelector("[data-ph-lb-stage]");
    imgEl = dialog.querySelector("[data-ph-lb-img]");
    captionEl = dialog.querySelector("[data-ph-lb-caption]");
    counterEl = dialog.querySelector("[data-ph-lb-counter]");
    dimsEl = dialog.querySelector("[data-ph-lb-dims]");
    zoomBtn = dialog.querySelector("[data-ph-lb-zoom]");
    rawLink = dialog.querySelector("[data-ph-lb-raw]");
    prevBtn = dialog.querySelector("[data-ph-lb-prev]");
    nextBtn = dialog.querySelector("[data-ph-lb-next]");

    const closeBtn = dialog.querySelector("[data-ph-lb-close]");
    closeBtn.addEventListener("click", closeLightbox);
    zoomBtn.addEventListener("click", function () {
      setZoom(!zoomed);
    });
    imgEl.addEventListener("click", function (ev) {
      ev.stopPropagation();
      setZoom(!zoomed);
    });
    imgEl.addEventListener("load", updateDimensionsBadge);
    prevBtn.addEventListener("click", function (ev) {
      ev.stopPropagation();
      step(-1);
    });
    nextBtn.addEventListener("click", function (ev) {
      ev.stopPropagation();
      step(1);
    });

    // Clicking backdrop or empty stage outside the image closes when not zoomed.
    dialog.addEventListener("click", function (ev) {
      if (ev.target === dialog || (ev.target === stageEl && !zoomed)) {
        closeLightbox();
      }
    });

    dialog.addEventListener("keydown", function (ev) {
      if (ev.key === "ArrowLeft" && !zoomed && items.length > 1) {
        ev.preventDefault();
        step(-1);
      } else if (ev.key === "ArrowRight" && !zoomed && items.length > 1) {
        ev.preventDefault();
        step(1);
      } else if (ev.key === "z" || ev.key === "Z") {
        ev.preventDefault();
        setZoom(!zoomed);
      }
    });

    dialog.addEventListener("close", function () {
      document.documentElement.classList.remove("ph-lightbox-open");
      setZoom(false);
      if (returnFocusEl && typeof returnFocusEl.focus === "function") {
        returnFocusEl.focus({ preventScroll: true });
      }
      returnFocusEl = null;
    });

    return dialog;
  }

  function renderCurrent() {
    const target = items[currentIndex];
    if (!target) return;
    ensureDialog();
    setZoom(false);

    const fullSrc =
      target.getAttribute("data-ph-full-src") ||
      target.currentSrc ||
      target.getAttribute("src") ||
      "";

    if (dimsEl) {
      dimsEl.textContent = "";
      dimsEl.hidden = true;
    }
    imgEl.src = fullSrc;
    imgEl.alt = target.getAttribute("alt") || "";
    rawLink.href = fullSrc;
    if (imgEl.complete) {
      updateDimensionsBadge();
    }

    const captionHtml = extractCaptionHtml(target);
    captionEl.innerHTML = captionHtml;
    captionEl.hidden = !captionHtml;

    const multi = items.length > 1;
    counterEl.textContent = multi
      ? `Figure ${currentIndex + 1} of ${items.length}`
      : "Figure";
    prevBtn.hidden = !multi;
    nextBtn.hidden = !multi;
  }

  function step(delta) {
    if (items.length < 2) return;
    currentIndex = (currentIndex + delta + items.length) % items.length;
    renderCurrent();
  }

  function openAt(index, triggerEl) {
    if (!items.length) return;
    currentIndex = Math.max(0, Math.min(index, items.length - 1));
    returnFocusEl = triggerEl || items[currentIndex];
    const dlg = ensureDialog();
    renderCurrent();
    document.documentElement.classList.add("ph-lightbox-open");
    if (!dlg.open) {
      if (typeof dlg.showModal === "function") {
        dlg.showModal();
      } else {
        dlg.setAttribute("open", "");
      }
    }
  }

  function closeLightbox() {
    if (!dialog || !dialog.open) return;
    dialog.close();
  }

  function bindImages() {
    items = collectImages();
    items.forEach(function (img) {
      if (img.dataset.phLightboxBound === "1") return;
      img.dataset.phLightboxBound = "1";
      img.classList.add("ph-lightbox-trigger");
      if (!img.hasAttribute("tabindex")) {
        img.setAttribute("tabindex", "0");
      }
      img.setAttribute("role", "button");
      img.setAttribute("aria-haspopup", "dialog");
      if (!img.getAttribute("title")) {
        img.setAttribute("title", "Click to view full-resolution image");
      }

      const figure = img.closest("figure, .quarto-figure");
      if (figure) {
        figure.classList.add("ph-has-lightbox");
      }

      function activate() {
        const idx = items.indexOf(img);
        openAt(idx >= 0 ? idx : 0, img);
      }

      img.addEventListener("click", function (ev) {
        ev.preventDefault();
        activate();
      });

      img.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          activate();
        }
      });
    });
  }

  function init() {
    bindImages();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }

  globalThis.PerfectHashLightbox = {
    init: init,
    openAt: openAt,
    close: closeLightbox,
  };
})();
