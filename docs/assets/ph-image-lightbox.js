// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Accessible high-resolution modal image lightbox for PerfectHash blog & guide
// figures. Sizes the dark-glass modal card to the exact aspect ratio of the
// displayed figure so there is zero dead whitespace on ultrawide/4K displays,
// and supports 1:1 / 2x detail zoom with click-drag panning.

(function () {
  "use strict";

  if (globalThis.PerfectHashLightbox?.init) return;

  const SELECTOR = [
    "img[data-ph-lightbox]",
    ".ph-blind-figure img",
    ".ph-blog-lightbox img",
  ].join(", ");

  let overlay = null;
  let cardEl = null;
  let toolbarEl = null;
  let stageEl = null;
  let imgEl = null;
  let captionEl = null;
  let counterEl = null;
  let dimsEl = null;
  let zoomBtn = null;
  let rawLink = null;
  let closeBtn = null;
  let prevBtn = null;
  let nextBtn = null;
  let items = [];
  let currentIndex = 0;
  let zoomed = false;
  let fittedWidth = 960;
  let zoomedWidth = 1600;
  let zoomLabel = "1:1 Actual Pixels";
  let returnFocusEl = null;
  let dragState = null;
  let backdropPressed = false;

  function isBlogArticlePage() {
    const path = window.location.pathname || "";
    if (!/\/blog\/.+/.test(path)) return false;
    return !document.querySelector(".quarto-listing");
  }

  function collectImages() {
    const query = isBlogArticlePage()
      ? `${SELECTOR}, main.content figure img, main.content .quarto-figure img, main.content p > img`
      : SELECTOR;
    const seen = new Set();
    const list = [];

    for (const img of document.querySelectorAll(query)) {
      if (!(img instanceof HTMLImageElement)) continue;
      if (seen.has(img)) continue;
      if (img.dataset.phLightbox === "false") continue;
      if (img.closest("a[href]")) continue;
      if (img.closest(".ph-lightbox-overlay")) continue;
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

  function syncCardGeometry() {
    if (!overlay || overlay.hidden || !cardEl || !imgEl) return;

    const nw = imgEl.naturalWidth || 1344;
    const nh = imgEl.naturalHeight || 756;
    const aspect = nw / Math.max(1, nh);

    const vw = document.documentElement.clientWidth || window.innerWidth || 1280;
    const vh = window.innerHeight || 800;

    // Reserve room for flanking prev/next buttons (>900px) plus measured toolbar/caption chrome.
    const sideAllowance = vw > 900 ? 168 : 24;
    const maxStageW = Math.max(180, Math.min(vw - sideAllowance, 1720, Math.round(nw * 1.38)));

    // Pre-seed card width so wrapped caption height reflects the candidate width.
    if (!zoomed) {
      cardEl.style.width = `${maxStageW}px`;
    }
    const toolbarH = (toolbarEl && toolbarEl.offsetHeight) || 46;
    const captionH =
      captionEl && !captionEl.hidden ? captionEl.offsetHeight || 56 : 0;
    const outerMargin = vh > 600 ? 44 : 16;
    const maxStageH = Math.max(
      110,
      Math.min(vh * 0.94 - toolbarH - captionH - outerMargin, Math.round(nh * 1.38))
    );

    let fitW = maxStageW;
    let fitH = fitW / aspect;
    if (fitH > maxStageH) {
      fitH = maxStageH;
      fitW = fitH * aspect;
    }
    fitW = Math.max(180, Math.round(fitW));
    fittedWidth = fitW;

    if (nw > fitW * 1.12) {
      zoomedWidth = nw;
      zoomLabel = "1:1 Actual Pixels";
    } else {
      zoomedWidth = Math.round(Math.max(nw * 1.65, fitW * 1.65));
      zoomLabel = "Zoom In";
    }

    if (zoomed) {
      const cardW = Math.min(vw - sideAllowance, zoomedWidth);
      cardEl.style.width = `${cardW}px`;
      imgEl.style.width = `${zoomedWidth}px`;
      zoomBtn.textContent = "Fit to Screen";
    } else {
      cardEl.style.width = `${fittedWidth}px`;
      imgEl.style.width = "100%";
      zoomBtn.textContent = zoomLabel;
    }
  }

  function setZoom(nextZoom) {
    zoomed = Boolean(nextZoom);
    if (!overlay || !zoomBtn) return;
    overlay.classList.toggle("is-zoomed", zoomed);
    zoomBtn.setAttribute("aria-pressed", zoomed ? "true" : "false");
    syncCardGeometry();
    if (stageEl) {
      if (zoomed) {
        // Center the zoomed canvas initially so the middle of the artwork is visible.
        requestAnimationFrame(function () {
          stageEl.scrollLeft = Math.max(0, (stageEl.scrollWidth - stageEl.clientWidth) / 2);
          stageEl.scrollTop = Math.max(0, (stageEl.scrollHeight - stageEl.clientHeight) / 3);
        });
      } else {
        stageEl.scrollTop = 0;
        stageEl.scrollLeft = 0;
      }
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
    syncCardGeometry();
  }

  function trapFocus(ev) {
    if (ev.key !== "Tab" || !overlay || overlay.hidden) return;
    const focusables = Array.from(
      overlay.querySelectorAll(
        'button:not([hidden]):not([disabled]), a[href]:not([hidden])'
      )
    );
    if (!focusables.length) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (ev.shiftKey && document.activeElement === first) {
      ev.preventDefault();
      last.focus();
    } else if (!ev.shiftKey && document.activeElement === last) {
      ev.preventDefault();
      first.focus();
    }
  }

  function onDocumentKeyDown(ev) {
    if (!overlay || overlay.hidden) return;
    if (ev.key === "Escape") {
      ev.preventDefault();
      closeLightbox();
    } else if (ev.key === "ArrowLeft" && !zoomed && items.length > 1) {
      ev.preventDefault();
      step(-1);
    } else if (ev.key === "ArrowRight" && !zoomed && items.length > 1) {
      ev.preventDefault();
      step(1);
    } else if (ev.key === "z" || ev.key === "Z") {
      ev.preventDefault();
      setZoom(!zoomed);
    } else if (ev.key === "Tab") {
      trapFocus(ev);
    }
  }

  function ensureOverlay() {
    if (overlay) return overlay;

    overlay = document.createElement("dialog");
    overlay.className = "ph-lightbox-overlay";
    overlay.setAttribute("aria-label", "High-resolution image viewer");
    overlay.style.background = "rgba(4, 7, 13, 0.86)";
    overlay.style.border = "0";
    overlay.style.margin = "0";
    overlay.hidden = true;
    overlay.innerHTML = `
      <button type="button" class="ph-lightbox-nav ph-lightbox-prev" data-ph-lb-prev aria-label="Previous image">‹</button>
      <div class="ph-lightbox-card" data-ph-lb-card>
        <header class="ph-lightbox-toolbar" data-ph-lb-toolbar>
          <div class="ph-lightbox-meta">
            <span class="ph-lightbox-counter" data-ph-lb-counter></span>
            <span class="ph-lightbox-dims" data-ph-lb-dims hidden></span>
          </div>
          <div class="ph-lightbox-actions">
            <button type="button" class="ph-lightbox-btn" data-ph-lb-zoom aria-pressed="false">1:1 Actual Pixels</button>
            <a class="ph-lightbox-btn" data-ph-lb-raw target="_blank" rel="noopener">Open Raw ↗</a>
            <button type="button" class="ph-lightbox-btn ph-lightbox-close" data-ph-lb-close aria-label="Close image viewer">✕</button>
          </div>
        </header>
        <div class="ph-lightbox-stage" data-ph-lb-stage>
          <img class="ph-lightbox-img" data-ph-lb-img alt="" draggable="false" />
        </div>
        <footer class="ph-lightbox-caption" data-ph-lb-caption></footer>
      </div>
      <button type="button" class="ph-lightbox-nav ph-lightbox-next" data-ph-lb-next aria-label="Next image">›</button>
    `;

    document.body.appendChild(overlay);

    cardEl = overlay.querySelector("[data-ph-lb-card]");
    toolbarEl = overlay.querySelector("[data-ph-lb-toolbar]");
    stageEl = overlay.querySelector("[data-ph-lb-stage]");
    imgEl = overlay.querySelector("[data-ph-lb-img]");
    captionEl = overlay.querySelector("[data-ph-lb-caption]");
    counterEl = overlay.querySelector("[data-ph-lb-counter]");
    dimsEl = overlay.querySelector("[data-ph-lb-dims]");
    zoomBtn = overlay.querySelector("[data-ph-lb-zoom]");
    rawLink = overlay.querySelector("[data-ph-lb-raw]");
    closeBtn = overlay.querySelector("[data-ph-lb-close]");
    prevBtn = overlay.querySelector("[data-ph-lb-prev]");
    nextBtn = overlay.querySelector("[data-ph-lb-next]");

    closeBtn.addEventListener("click", closeLightbox);
    zoomBtn.addEventListener("click", function () {
      setZoom(!zoomed);
    });

    // Click to toggle zoom; click-and-drag to pan when zoomed.
    stageEl.addEventListener("mousedown", function (ev) {
      if (!zoomed || ev.button !== 0) return;
      dragState = {
        startX: ev.clientX,
        startY: ev.clientY,
        scrollLeft: stageEl.scrollLeft,
        scrollTop: stageEl.scrollTop,
        moved: false,
      };
      stageEl.classList.add("is-dragging");
    });

    window.addEventListener("mousemove", function (ev) {
      if (!dragState || !stageEl) return;
      const dx = ev.clientX - dragState.startX;
      const dy = ev.clientY - dragState.startY;
      if (Math.abs(dx) > 4 || Math.abs(dy) > 4) {
        dragState.moved = true;
      }
      stageEl.scrollLeft = dragState.scrollLeft - dx;
      stageEl.scrollTop = dragState.scrollTop - dy;
    });

    window.addEventListener("mouseup", function () {
      if (!dragState) return;
      if (stageEl) stageEl.classList.remove("is-dragging");
      const wasMoved = dragState.moved;
      dragState = null;
      if (wasMoved) {
        stageEl.dataset.phJustDragged = "1";
        setTimeout(function () {
          delete stageEl.dataset.phJustDragged;
        }, 60);
      }
    });

    imgEl.addEventListener("click", function (ev) {
      ev.stopPropagation();
      if (stageEl && stageEl.dataset.phJustDragged === "1") return;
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

    overlay.addEventListener("mousedown", function (ev) {
      backdropPressed = ev.target === overlay;
    });

    overlay.addEventListener("click", function (ev) {
      const cleanBackdropClick =
        backdropPressed &&
        ev.target === overlay &&
        !(stageEl && stageEl.dataset.phJustDragged === "1");
      backdropPressed = false;
      if (cleanBackdropClick) {
        closeLightbox();
      }
    });

    overlay.addEventListener("close", function () {
      overlay.hidden = true;
      document.documentElement.classList.remove("ph-lightbox-open");
      setZoom(false);
      if (returnFocusEl && typeof returnFocusEl.focus === "function") {
        returnFocusEl.focus({ preventScroll: true });
      }
      returnFocusEl = null;
    });

    document.addEventListener("keydown", onDocumentKeyDown);
    window.addEventListener("resize", syncCardGeometry);

    return overlay;
  }

  function renderCurrent() {
    const target = items[currentIndex];
    if (!target) return;
    ensureOverlay();

    zoomed = false;
    overlay.classList.remove("is-zoomed");
    zoomBtn.setAttribute("aria-pressed", "false");
    if (stageEl) {
      stageEl.scrollTop = 0;
      stageEl.scrollLeft = 0;
    }

    const fullSrc =
      target.getAttribute("data-ph-full-src") ||
      target.currentSrc ||
      target.getAttribute("src") ||
      "";

    const captionHtml = extractCaptionHtml(target);
    captionEl.innerHTML = captionHtml;
    captionEl.hidden = !captionHtml;

    const multi = items.length > 1;
    counterEl.textContent = multi
      ? `Figure ${currentIndex + 1} of ${items.length}`
      : "Figure";
    prevBtn.hidden = !multi;
    nextBtn.hidden = !multi;

    if (dimsEl) {
      dimsEl.textContent = "";
      dimsEl.hidden = true;
    }

    // Seed initial aspect ratio from the already-rendered page thumbnail if available.
    if (target.naturalWidth > 0 && target.naturalHeight > 0) {
      dimsEl.textContent = `${target.naturalWidth} × ${target.naturalHeight} px`;
      dimsEl.hidden = false;
    }

    imgEl.src = fullSrc;
    imgEl.alt = target.getAttribute("alt") || "";
    rawLink.href = fullSrc;

    if (imgEl.complete && imgEl.naturalWidth > 0) {
      updateDimensionsBadge();
    } else {
      syncCardGeometry();
    }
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
    const el = ensureOverlay();
    el.hidden = false;
    document.documentElement.classList.add("ph-lightbox-open");
    if (!el.open) {
      if (typeof el.showModal === "function") {
        el.showModal();
      } else {
        el.setAttribute("open", "");
      }
    }
    renderCurrent();
    requestAnimationFrame(function () {
      syncCardGeometry();
      if (closeBtn) closeBtn.focus({ preventScroll: true });
    });
  }

  function closeLightbox() {
    if (!overlay || overlay.hidden) return;
    if (overlay.open && typeof overlay.close === "function") {
      overlay.close();
      return;
    }
    overlay.hidden = true;
    document.documentElement.classList.remove("ph-lightbox-open");
    setZoom(false);
    if (returnFocusEl && typeof returnFocusEl.focus === "function") {
      returnFocusEl.focus({ preventScroll: true });
    }
    returnFocusEl = null;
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
