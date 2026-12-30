// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Accessible full-screen modal viewer for PerfectHash blog & guide figures,
// live 60 FPS capture videos, and inline SVG architecture diagrams.
// Supports edge-to-edge viewport sizing (no narrow width cap on 4K/ultrawide
// monitors), OS Fullscreen (F), multi-level 1:1 / 2x pixel zoom (Z / + / - /
// Ctrl+wheel) with click-drag panning (including live video zoom!), and
// keyboard gallery navigation.

(function () {
  "use strict";

  if (globalThis.PerfectHashLightbox?.init) return;

  const IMAGE_SELECTOR = [
    "img[data-ph-lightbox]",
    ".ph-blind-figure img",
    ".ph-blog-lightbox img",
  ].join(", ");

  const VIDEO_SELECTOR = [
    ".ph-video-frame video",
    "video[data-ph-lightbox]",
  ].join(", ");

  const DIAGRAM_SELECTOR = ".ph-diagram-wrap";

  let overlay = null;
  let cardEl = null;
  let toolbarEl = null;
  let stageEl = null;
  let imgEl = null;
  let videoEl = null;
  let svgWrapEl = null;
  let captionEl = null;
  let counterEl = null;
  let dimsEl = null;
  let zoomBtn = null;
  let zoomOutBtn = null;
  let fullBtn = null;
  let captionBtn = null;
  let rawLink = null;
  let closeBtn = null;
  let prevBtn = null;
  let nextBtn = null;

  let items = [];
  let currentIndex = 0;
  let zoomScale = 1; // 1 = fit viewport, >1 = explicit pixel zoom multiplier over fit (or 1:1 native)
  let zoomMode = "fit"; // "fit" | "native" | "2x"
  let fittedWidth = 1280;
  let fittedHeight = 720;
  let nativeWidth = 1920;
  let nativeHeight = 1080;
  let ownsFullscreen = false;
  let maximizedFallback = false;
  let captionHidden = false;
  let returnFocusEl = null;
  let activeInlineVideo = null;
  let activeVideoReady = false;
  let pendingVideoMetaHandler = null;
  let renderSeq = 0;
  let activeImageSeq = 0;
  let lastWheelZoomAt = 0;
  let wheelDeltaAccum = 0;
  let inertSiblings = [];
  let dragState = null;
  let backdropPressed = false;

  function isBlogArticlePage() {
    const path = window.location.pathname || "";
    if (!/\/blog\/.+/.test(path)) return false;
    return !document.querySelector(".quarto-listing");
  }

  function escapeHtml(str) {
    return (str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function namespaceSvgIds(svgRoot) {
    const idMap = new Map();
    for (const node of svgRoot.querySelectorAll("[id]")) {
      const oldId = node.getAttribute("id");
      if (!oldId) continue;
      const newId = `${oldId}-lb`;
      idMap.set(oldId, newId);
      node.setAttribute("id", newId);
    }
    if (!idMap.size) return;

    const rewriteTokenList = function (el, attr) {
      const val = el.getAttribute(attr);
      if (!val) return;
      const updated = val
        .trim()
        .split(/\s+/)
        .map(function (tok) {
          return idMap.get(tok) || tok;
        })
        .join(" ");
      el.setAttribute(attr, updated);
    };

    const allNodes = [svgRoot].concat(
      Array.from(svgRoot.querySelectorAll("*"))
    );
    for (const el of allNodes) {
      rewriteTokenList(el, "aria-labelledby");
      rewriteTokenList(el, "aria-describedby");
      for (const hrefAttr of ["href", "xlink:href"]) {
        const hv = el.getAttribute(hrefAttr);
        if (hv && hv.startsWith("#")) {
          const mapped = idMap.get(hv.slice(1));
          if (mapped) el.setAttribute(hrefAttr, `#${mapped}`);
        }
      }
      for (const attr of Array.from(el.attributes || [])) {
        if (attr.value && attr.value.includes("url(#")) {
          const replaced = attr.value.replace(
            /url\(#([^)\s]+)\)/g,
            function (full, refId) {
              const mapped = idMap.get(refId);
              return mapped ? `url(#${mapped})` : full;
            }
          );
          if (replaced !== attr.value) {
            el.setAttribute(attr.name, replaced);
          }
        }
      }
    }
  }

  function parseSvgDimensions(svg) {
    const vb = svg.getAttribute("viewBox");
    if (vb) {
      const parts = vb
        .trim()
        .split(/[\s,]+/)
        .map(Number);
      if (parts.length === 4 && parts[2] > 0 && parts[3] > 0) {
        return { w: parts[2], h: parts[3] };
      }
    }
    const rect = svg.getBoundingClientRect();
    return {
      w: Math.round(rect.width) || 1120,
      h: Math.round(rect.height) || 760,
    };
  }

  function collectItems() {
    const imgQuery = isBlogArticlePage()
      ? `${IMAGE_SELECTOR}, main.content figure img, main.content .quarto-figure img, main.content p > img`
      : IMAGE_SELECTOR;

    const candidates = [];
    const seenEls = new Set();

    for (const el of document.querySelectorAll(
      `${imgQuery}, ${VIDEO_SELECTOR}, ${DIAGRAM_SELECTOR}`
    )) {
      if (seenEls.has(el)) continue;
      if (el.closest(".ph-lightbox-overlay")) continue;
      if (el.dataset && el.dataset.phLightbox === "false") continue;

      if (el instanceof HTMLImageElement) {
        if (el.closest("a[href]")) continue;
        seenEls.add(el);
        candidates.push({ kind: "image", el: el });
      } else if (el instanceof HTMLVideoElement) {
        seenEls.add(el);
        candidates.push({ kind: "video", el: el });
      } else if (el.matches && el.matches(DIAGRAM_SELECTOR)) {
        const svg =
          el.querySelector(".ph-diagram-desktop svg") ||
          el.querySelector("svg");
        if (!svg) continue;
        seenEls.add(el);
        candidates.push({ kind: "svg", el: el, svg: svg });
      }
    }
    return candidates;
  }

  function extractCaptionHtml(item) {
    const el = item.el;
    const explicit = el.getAttribute("data-ph-caption");
    if (explicit) return explicit;
    const figure =
      el.closest("figure, .quarto-figure, .ph-diagram-wrap") ||
      (el.querySelector ? el : null);
    if (figure) {
      const cap = figure.querySelector(
        "figcaption, .figure-caption, .ph-diagram-caption"
      );
      if (cap && cap.innerHTML.trim()) {
        return cap.innerHTML.trim();
      }
    }
    if (item.kind === "svg" && item.svg) {
      const titleEl = item.svg.querySelector("title");
      if (titleEl && titleEl.textContent.trim()) {
        return escapeHtml(titleEl.textContent.trim());
      }
    }
    const alt =
      el.getAttribute("alt") || el.getAttribute("aria-label") || "";
    return escapeHtml(alt);
  }

  function getVideoSrc(video) {
    if (video.currentSrc) return video.currentSrc;
    const srcAttr = video.getAttribute("src");
    if (srcAttr) return srcAttr;
    const sourceEl = video.querySelector("source[src]");
    return sourceEl ? sourceEl.getAttribute("src") || "" : "";
  }

  function isFullscreenActive() {
    return Boolean(overlay && document.fullscreenElement === overlay);
  }

  function isExpandedView() {
    return isFullscreenActive() || maximizedFallback;
  }

  function syncFullscreenClass() {
    if (!overlay) return;
    const nativeFull = isFullscreenActive();
    const full = nativeFull || maximizedFallback;
    overlay.classList.toggle("is-fullscreen", full);
    if (fullBtn) {
      fullBtn.setAttribute("aria-pressed", full ? "true" : "false");
      fullBtn.textContent = nativeFull
        ? "Exit Fullscreen"
        : maximizedFallback
        ? "Exit Maximize"
        : "⛶ Fullscreen";
    }
  }

  function computeZoomSteps(fitW) {
    const item = items[currentIndex];
    if (item && item.kind === "svg") {
      return {
        step1Width: Math.round(fitW * 1.75),
        step1Label: "Zoom 1.75×",
        step2Width: Math.round(fitW * 2.5),
        step2Label: "Zoom 2.5×",
      };
    }
    if (nativeWidth > Math.round(fitW * 1.05)) {
      return {
        step1Width: nativeWidth,
        step1Label: `1:1 Pixels (${nativeWidth}px)`,
        step2Width: nativeWidth * 2,
        step2Label: `2× Pixels (${nativeWidth * 2}px)`,
      };
    }
    return {
      step1Width: Math.round(fitW * 1.5),
      step1Label: "Zoom 1.5×",
      step2Width: Math.round(fitW * 2.25),
      step2Label: "Zoom 2.25×",
    };
  }

  function computeTargetPixelWidth(fitW) {
    const steps = computeZoomSteps(fitW);
    if (zoomMode === "fit") {
      zoomScale = 1;
      return fitW;
    }
    if (zoomMode === "native") {
      zoomScale = steps.step1Width / Math.max(1, fitW);
      return steps.step1Width;
    }
    if (zoomMode === "2x") {
      zoomScale = steps.step2Width / Math.max(1, fitW);
      return steps.step2Width;
    }
    return Math.round(fitW * Math.max(1, zoomScale));
  }

  function updateZoomButtons(fitW) {
    if (!zoomBtn) return;
    const steps = computeZoomSteps(fitW);
    if (zoomMode === "fit") {
      zoomBtn.textContent = steps.step1Label;
      zoomBtn.setAttribute("aria-pressed", "false");
    } else if (zoomMode === "native") {
      zoomBtn.textContent = steps.step2Label;
      zoomBtn.setAttribute("aria-pressed", "true");
    } else {
      zoomBtn.textContent = "Fit Screen";
      zoomBtn.setAttribute("aria-pressed", "true");
    }
    if (zoomOutBtn) {
      zoomOutBtn.hidden = zoomMode === "fit";
    }
  }

  function syncCardGeometry() {
    if (!overlay || overlay.hidden || !cardEl) return;
    const item = items[currentIndex];
    if (!item) return;

    syncFullscreenClass();
    const full = isExpandedView();

    const nw = Math.max(160, nativeWidth || 1920);
    const nh = Math.max(120, nativeHeight || 1080);
    const aspect = nw / nh;

    const vw =
      document.documentElement.clientWidth || window.innerWidth || 1440;
    const vh = window.innerHeight || 900;

    // Fill the screen! No artificial 1720px ceiling on 4K/ultrawide displays.
    const sideAllowance = full ? 0 : vw > 1040 ? 124 : 16;
    const outerMargin = full ? 0 : vh > 640 ? 20 : 8;
    const maxStageW = Math.max(240, vw - sideAllowance);

    const hasCaptionContent =
      captionEl && captionEl.innerHTML.trim().length > 0;
    if (captionEl) {
      captionEl.hidden = !hasCaptionContent || captionHidden;
    }
    if (captionBtn) {
      captionBtn.hidden = !hasCaptionContent;
      captionBtn.setAttribute(
        "aria-pressed",
        !captionHidden ? "true" : "false"
      );
      captionBtn.textContent = captionHidden ? "Show Caption" : "Hide Caption";
    }

    cardEl.style.width = full ? "100vw" : `${maxStageW}px`;

    const toolbarH = (toolbarEl && toolbarEl.offsetHeight) || 46;
    const captionH =
      captionEl && !captionEl.hidden ? captionEl.offsetHeight || 52 : 0;
    const availH = Math.max(
      160,
      (full ? vh : vh * 0.97) - toolbarH - captionH - outerMargin
    );

    // Allow upscaling cleanly so figures & 1440p/4K captures fill large screens.
    let fitW = maxStageW;
    let fitH = fitW / aspect;
    if (fitH > availH) {
      fitH = availH;
      fitW = fitH * aspect;
    }
    fitW = Math.max(220, Math.round(fitW));
    fitH = Math.max(140, Math.round(fitH));
    fittedWidth = fitW;
    fittedHeight = fitH;

    const targetW = computeTargetPixelWidth(fitW);
    const targetH = Math.round(targetW / aspect);
    const isZoomed = zoomMode !== "fit";
    overlay.classList.toggle("is-zoomed", isZoomed);
    updateZoomButtons(fitW);

    const cardW = full
      ? vw
      : isZoomed
      ? maxStageW
      : Math.max(Math.min(maxStageW, Math.max(fitW, 1220)), fitW);
    cardEl.style.width = full ? "100vw" : `${cardW}px`;
    cardEl.style.height = full ? "100dvh" : "auto";

    const activeMedia =
      item.kind === "video"
        ? videoEl
        : item.kind === "svg"
        ? svgWrapEl
        : imgEl;

    if (activeMedia) {
      if (isZoomed) {
        activeMedia.style.width = `${targetW}px`;
        activeMedia.style.height =
          item.kind === "svg" ? `${targetH}px` : "auto";
      } else {
        activeMedia.style.width = `${fitW}px`;
        activeMedia.style.height =
          item.kind === "svg" ? `${fitH}px` : "auto";
      }
    }
  }

  function centerStageScroll(focusX, focusY) {
    if (!stageEl) return;
    requestAnimationFrame(function () {
      const fx = typeof focusX === "number" ? focusX : 0.5;
      const fy = typeof focusY === "number" ? focusY : 0.34;
      stageEl.scrollLeft = Math.max(
        0,
        (stageEl.scrollWidth - stageEl.clientWidth) * fx
      );
      stageEl.scrollTop = Math.max(
        0,
        (stageEl.scrollHeight - stageEl.clientHeight) * fy
      );
    });
  }

  function setZoomMode(nextMode, clientX, clientY) {
    const prevScrollW = stageEl ? stageEl.scrollWidth : 1;
    const prevScrollH = stageEl ? stageEl.scrollHeight : 1;
    let focusX = 0.5;
    let focusY = 0.34;

    const item = items[currentIndex];
    if (item && item.el && item.el.dataset.phFocusX) {
      const parsed = parseFloat(item.el.dataset.phFocusX);
      if (!Number.isNaN(parsed)) focusX = parsed;
    }

    if (
      stageEl &&
      typeof clientX === "number" &&
      typeof clientY === "number"
    ) {
      const rect = stageEl.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        focusX = Math.max(
          0,
          Math.min(
            1,
            (stageEl.scrollLeft + (clientX - rect.left)) /
              Math.max(1, prevScrollW)
          )
        );
        focusY = Math.max(
          0,
          Math.min(
            1,
            (stageEl.scrollTop + (clientY - rect.top)) /
              Math.max(1, prevScrollH)
          )
        );
      }
    }

    zoomMode = nextMode;
    syncCardGeometry();

    if (stageEl) {
      if (zoomMode !== "fit") {
        centerStageScroll(focusX, focusY);
      } else {
        stageEl.scrollTop = 0;
        stageEl.scrollLeft = 0;
      }
    }
  }

  function cycleZoom(clientX, clientY) {
    if (zoomMode === "fit") {
      setZoomMode("native", clientX, clientY);
    } else if (zoomMode === "native") {
      setZoomMode("2x", clientX, clientY);
    } else {
      setZoomMode("fit");
    }
  }

  function requestOverlayFullscreen() {
    if (!overlay) return;
    if (typeof overlay.requestFullscreen === "function") {
      overlay
        .requestFullscreen()
        .then(function () {
          ownsFullscreen = true;
          maximizedFallback = false;
          syncCardGeometry();
        })
        .catch(function () {
          ownsFullscreen = false;
          maximizedFallback = true;
          syncCardGeometry();
        });
    } else {
      maximizedFallback = true;
      syncCardGeometry();
    }
  }

  function toggleFullscreen() {
    if (!overlay) return;
    if (isFullscreenActive()) {
      ownsFullscreen = false;
      maximizedFallback = false;
      document.exitFullscreen().catch(function () {});
      syncCardGeometry();
      return;
    }
    if (maximizedFallback) {
      maximizedFallback = false;
      syncCardGeometry();
      return;
    }
    requestOverlayFullscreen();
  }

  function updateImageDimensions() {
    if (!imgEl || !dimsEl || !overlay || overlay.hidden) return;
    const item = items[currentIndex];
    if (!item || item.kind !== "image" || activeImageSeq !== renderSeq) return;
    if (imgEl.naturalWidth > 0 && imgEl.naturalHeight > 0) {
      nativeWidth = imgEl.naturalWidth;
      nativeHeight = imgEl.naturalHeight;
      dimsEl.textContent = `${nativeWidth} × ${nativeHeight} px`;
      dimsEl.hidden = false;
    }
    syncCardGeometry();
  }

  function updateVideoDimensions() {
    if (!videoEl || !dimsEl || !overlay || overlay.hidden) return;
    const item = items[currentIndex];
    if (!item || item.kind !== "video") return;
    if (videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
      activeVideoReady = true;
      nativeWidth = videoEl.videoWidth;
      nativeHeight = videoEl.videoHeight;
      dimsEl.textContent = `${nativeWidth} × ${nativeHeight} px`;
      dimsEl.hidden = false;
    }
    syncCardGeometry();
  }

  function releaseActiveVideo() {
    if (!videoEl) return;
    if (pendingVideoMetaHandler) {
      videoEl.removeEventListener("loadedmetadata", pendingVideoMetaHandler);
      pendingVideoMetaHandler = null;
    }
    const wasReady = activeVideoReady;
    const closedTime = videoEl.currentTime;
    const closedTrackModes = Array.from(videoEl.textTracks || []).map(
      function (t) {
        return t.mode;
      }
    );
    activeVideoReady = false;
    videoEl.pause();
    for (const trk of Array.from(videoEl.querySelectorAll("track"))) {
      trk.remove();
    }
    videoEl.removeAttribute("src");
    videoEl.load();
    videoEl.hidden = true;

    if (activeInlineVideo) {
      try {
        if (wasReady && Number.isFinite(closedTime) && closedTime >= 0) {
          activeInlineVideo.currentTime = closedTime;
        }
        const inlineTracks = activeInlineVideo.textTracks || [];
        for (
          let i = 0;
          i < closedTrackModes.length && i < inlineTracks.length;
          i += 1
        ) {
          inlineTracks[i].mode = closedTrackModes[i];
        }
      } catch (_) {
        // Ignore seek errors on unloaded media.
      }
      activeInlineVideo = null;
    }
  }

  function setBackgroundInert(makeInert) {
    if (makeInert) {
      for (const child of Array.from(document.body.children)) {
        if (child === overlay) continue;
        if (!child.inert) {
          child.inert = true;
          inertSiblings.push(child);
        }
      }
    } else {
      while (inertSiblings.length) {
        const el = inertSiblings.pop();
        if (el) el.inert = false;
      }
    }
  }

  function trapFocus(ev) {
    if (ev.key !== "Tab" || !overlay || overlay.hidden) return;
    const focusables = Array.from(
      overlay.querySelectorAll(
        "button:not([hidden]):not([disabled]), a[href]:not([hidden]), video:not([hidden])"
      )
    );
    if (!focusables.length) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    const active = document.activeElement;
    if (!overlay.contains(active) || active === overlay || !focusables.includes(active)) {
      ev.preventDefault();
      (ev.shiftKey ? last : first).focus();
    } else if (ev.shiftKey && active === first) {
      ev.preventDefault();
      last.focus();
    } else if (!ev.shiftKey && active === last) {
      ev.preventDefault();
      first.focus();
    }
  }

  function onDocumentKeyDown(ev) {
    if (!overlay || overlay.hidden) return;
    if (ev.key === "Escape") {
      if (isFullscreenActive()) {
        ownsFullscreen = false;
        maximizedFallback = false;
        document.exitFullscreen().catch(function () {});
        setTimeout(syncCardGeometry, 40);
        return;
      }
      if (maximizedFallback) {
        ev.preventDefault();
        maximizedFallback = false;
        syncCardGeometry();
        return;
      }
      ev.preventDefault();
      closeLightbox();
      return;
    }
    if (ev.key === "Tab") {
      trapFocus(ev);
      return;
    }
    // Preserve modified browser shortcuts (Ctrl+C copy, Ctrl+F find, Ctrl+/-/0 zoom, Alt+Arrow).
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;

    if (ev.key === "ArrowLeft" && zoomMode === "fit" && items.length > 1) {
      if (document.activeElement === videoEl) return;
      ev.preventDefault();
      step(-1);
    } else if (ev.key === "ArrowRight" && zoomMode === "fit" && items.length > 1) {
      if (document.activeElement === videoEl) return;
      ev.preventDefault();
      step(1);
    } else if (ev.key === "z" || ev.key === "Z" || ev.key === "+" || ev.key === "=") {
      ev.preventDefault();
      cycleZoom();
    } else if (ev.key === "-" || ev.key === "0") {
      ev.preventDefault();
      setZoomMode("fit");
    } else if (ev.key === "f" || ev.key === "F") {
      ev.preventDefault();
      toggleFullscreen();
    } else if (ev.key === "c" || ev.key === "C") {
      ev.preventDefault();
      captionHidden = !captionHidden;
      syncCardGeometry();
    }
  }

  function ensureOverlay() {
    if (overlay) return overlay;

    overlay = document.createElement("div");
    overlay.className = "ph-lightbox-overlay";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-modal", "true");
    overlay.setAttribute("aria-label", "Full-screen media and diagram viewer");
    overlay.tabIndex = -1;
    overlay.style.background = "rgba(4, 7, 13, 0.92)";
    overlay.style.border = "0";
    overlay.style.margin = "0";
    overlay.hidden = true;
    overlay.innerHTML = `
      <button type="button" class="ph-lightbox-nav ph-lightbox-prev" data-ph-lb-prev aria-label="Previous figure">‹</button>
      <div class="ph-lightbox-card" data-ph-lb-card>
        <header class="ph-lightbox-toolbar" data-ph-lb-toolbar>
          <div class="ph-lightbox-meta">
            <span class="ph-lightbox-counter" data-ph-lb-counter></span>
            <span class="ph-lightbox-dims" data-ph-lb-dims hidden></span>
            <span class="ph-lightbox-hint">Drag to pan when zoomed · Keys: F fullscreen · Z zoom · C caption</span>
          </div>
          <div class="ph-lightbox-actions">
            <button type="button" class="ph-lightbox-btn" data-ph-lb-zoom aria-pressed="false">1:1 Pixels</button>
            <button type="button" class="ph-lightbox-btn" data-ph-lb-zoom-out hidden>Fit</button>
            <button type="button" class="ph-lightbox-btn ph-lightbox-btn-accent" data-ph-lb-full aria-pressed="false">⛶ Fullscreen</button>
            <button type="button" class="ph-lightbox-btn" data-ph-lb-cap-toggle aria-pressed="true">Hide Caption</button>
            <a class="ph-lightbox-btn" data-ph-lb-raw target="_blank" rel="noopener">Open Raw ↗</a>
            <button type="button" class="ph-lightbox-btn ph-lightbox-close" data-ph-lb-close aria-label="Close viewer">✕</button>
          </div>
        </header>
        <div class="ph-lightbox-stage" data-ph-lb-stage>
          <img class="ph-lightbox-img" data-ph-lb-img alt="" draggable="false" />
          <video class="ph-lightbox-video" data-ph-lb-video controls playsinline preload="metadata" hidden></video>
          <div class="ph-lightbox-svg-wrap" data-ph-lb-svg hidden></div>
        </div>
        <footer class="ph-lightbox-caption" data-ph-lb-caption></footer>
      </div>
      <button type="button" class="ph-lightbox-nav ph-lightbox-next" data-ph-lb-next aria-label="Next figure">›</button>
    `;

    document.body.appendChild(overlay);

    cardEl = overlay.querySelector("[data-ph-lb-card]");
    toolbarEl = overlay.querySelector("[data-ph-lb-toolbar]");
    stageEl = overlay.querySelector("[data-ph-lb-stage]");
    imgEl = overlay.querySelector("[data-ph-lb-img]");
    videoEl = overlay.querySelector("[data-ph-lb-video]");
    svgWrapEl = overlay.querySelector("[data-ph-lb-svg]");
    captionEl = overlay.querySelector("[data-ph-lb-caption]");
    counterEl = overlay.querySelector("[data-ph-lb-counter]");
    dimsEl = overlay.querySelector("[data-ph-lb-dims]");
    zoomBtn = overlay.querySelector("[data-ph-lb-zoom]");
    zoomOutBtn = overlay.querySelector("[data-ph-lb-zoom-out]");
    fullBtn = overlay.querySelector("[data-ph-lb-full]");
    captionBtn = overlay.querySelector("[data-ph-lb-cap-toggle]");
    rawLink = overlay.querySelector("[data-ph-lb-raw]");
    closeBtn = overlay.querySelector("[data-ph-lb-close]");
    prevBtn = overlay.querySelector("[data-ph-lb-prev]");
    nextBtn = overlay.querySelector("[data-ph-lb-next]");

    closeBtn.addEventListener("click", closeLightbox);
    zoomBtn.addEventListener("click", function () {
      cycleZoom();
    });
    zoomOutBtn.addEventListener("click", function () {
      setZoomMode("fit");
    });
    fullBtn.addEventListener("click", toggleFullscreen);
    captionBtn.addEventListener("click", function () {
      captionHidden = !captionHidden;
      syncCardGeometry();
    });

    // Click-and-drag to pan when zoomed across images, SVGs, or zoomed video.
    stageEl.addEventListener("mousedown", function (ev) {
      if (zoomMode === "fit" || ev.button !== 0) return;
      // Leave the bottom 48px of a video free so native timeline scrubbing works cleanly.
      if (videoEl && !videoEl.hidden) {
        const vRect = videoEl.getBoundingClientRect();
        if (ev.clientY >= vRect.bottom - 52) return;
      }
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
      if (wasMoved && stageEl) {
        stageEl.dataset.phJustDragged = "1";
        setTimeout(function () {
          delete stageEl.dataset.phJustDragged;
        }, 70);
      }
    });

    // Suppress post-drag click on zoomed video, image, or SVG so panning never toggles play/pause.
    stageEl.addEventListener(
      "click",
      function (ev) {
        if (stageEl && stageEl.dataset.phJustDragged === "1") {
          ev.preventDefault();
          ev.stopPropagation();
        }
      },
      true
    );

    // Ctrl+wheel or Meta+wheel zooms smoothly around the cursor with pinch-burst throttling.
    stageEl.addEventListener(
      "wheel",
      function (ev) {
        if (!ev.ctrlKey && !ev.metaKey) return;
        ev.preventDefault();
        const now = Date.now();
        if (now - lastWheelZoomAt < 150) return;
        wheelDeltaAccum += ev.deltaY;
        if (Math.abs(wheelDeltaAccum) < 20) return;
        const dir = wheelDeltaAccum;
        wheelDeltaAccum = 0;
        lastWheelZoomAt = now;
        if (dir < 0) {
          if (zoomMode === "fit") setZoomMode("native", ev.clientX, ev.clientY);
          else if (zoomMode === "native")
            setZoomMode("2x", ev.clientX, ev.clientY);
        } else if (dir > 0) {
          if (zoomMode === "2x") setZoomMode("native", ev.clientX, ev.clientY);
          else if (zoomMode === "native") setZoomMode("fit");
        }
      },
      { passive: false }
    );

    imgEl.addEventListener("click", function (ev) {
      ev.stopPropagation();
      if (stageEl && stageEl.dataset.phJustDragged === "1") return;
      cycleZoom(ev.clientX, ev.clientY);
    });

    svgWrapEl.addEventListener("click", function (ev) {
      ev.stopPropagation();
      if (stageEl && stageEl.dataset.phJustDragged === "1") return;
      if (ev.target && ev.target.closest && ev.target.closest("a[href]")) return;
      cycleZoom(ev.clientX, ev.clientY);
    });

    imgEl.addEventListener("load", updateImageDimensions);
    videoEl.addEventListener("loadedmetadata", updateVideoDimensions);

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

    document.addEventListener("fullscreenchange", function () {
      if (!isFullscreenActive()) {
        ownsFullscreen = false;
      }
      syncCardGeometry();
    });

    document.addEventListener("keydown", onDocumentKeyDown);
    window.addEventListener("resize", syncCardGeometry);

    return overlay;
  }

  function renderCurrent() {
    const item = items[currentIndex];
    if (!item) return;
    ensureOverlay();

    renderSeq += 1;
    activeImageSeq = 0;
    releaseActiveVideo();
    imgEl.hidden = true;
    imgEl.removeAttribute("src");
    videoEl.hidden = true;
    svgWrapEl.hidden = true;
    svgWrapEl.innerHTML = "";

    zoomMode = "fit";
    zoomScale = 1;
    overlay.classList.remove("is-zoomed");
    if (stageEl) {
      stageEl.scrollTop = 0;
      stageEl.scrollLeft = 0;
    }

    const captionHtml = extractCaptionHtml(item);
    captionEl.innerHTML = captionHtml;

    const multi = items.length > 1;
    const kindLabel =
      item.kind === "video"
        ? "Video"
        : item.kind === "svg"
        ? "Diagram"
        : "Figure";
    counterEl.textContent = multi
      ? `${kindLabel} ${currentIndex + 1} of ${items.length}`
      : kindLabel;
    prevBtn.hidden = !multi;
    nextBtn.hidden = !multi;

    if (dimsEl) {
      dimsEl.textContent = "";
      dimsEl.hidden = true;
    }

    if (item.kind === "image") {
      const target = item.el;
      const fullSrc =
        target.getAttribute("data-ph-full-src") ||
        target.currentSrc ||
        target.getAttribute("src") ||
        "";
      activeImageSeq = renderSeq;
      nativeWidth = target.naturalWidth || 1920;
      nativeHeight = target.naturalHeight || 1080;
      if (target.naturalWidth > 0 && target.naturalHeight > 0) {
        dimsEl.textContent = `${nativeWidth} × ${nativeHeight} px`;
        dimsEl.hidden = false;
      }
      imgEl.hidden = false;
      imgEl.src = fullSrc;
      imgEl.alt = target.getAttribute("alt") || "";
      rawLink.href = fullSrc;
      rawLink.hidden = !fullSrc;
      if (imgEl.complete && imgEl.naturalWidth > 0) {
        updateImageDimensions();
      } else {
        syncCardGeometry();
      }
    } else if (item.kind === "video") {
      const inlineVid = item.el;
      const vSrc = getVideoSrc(inlineVid);
      activeInlineVideo = inlineVid;
      const resumeAt = inlineVid.currentTime || 0;
      const rate = inlineVid.playbackRate || 1;
      const muted = inlineVid.muted;
      const volume = inlineVid.volume;
      const inlineTrackModes = Array.from(inlineVid.textTracks || []).map(
        function (t) {
          return t.mode;
        }
      );
      for (const cand of items) {
        if (cand.kind === "video" && cand.el && !cand.el.paused) {
          cand.el.pause();
        }
      }

      nativeWidth = inlineVid.videoWidth || 2560;
      nativeHeight = inlineVid.videoHeight || 1440;
      dimsEl.textContent = `${nativeWidth} × ${nativeHeight} px`;
      dimsEl.hidden = false;

      videoEl.hidden = false;
      const poster = inlineVid.getAttribute("poster");
      if (poster) videoEl.setAttribute("poster", poster);
      else videoEl.removeAttribute("poster");
      for (const srcTrack of Array.from(inlineVid.querySelectorAll("track"))) {
        const clonedTrack = document.createElement("track");
        for (const attr of ["kind", "srclang", "label"]) {
          const val = srcTrack.getAttribute(attr);
          if (val !== null) clonedTrack.setAttribute(attr, val);
        }
        if (srcTrack.hasAttribute("default")) {
          clonedTrack.setAttribute("default", "");
        }
        const trackHref = srcTrack.src || srcTrack.getAttribute("src") || "";
        if (trackHref) clonedTrack.src = trackHref;
        videoEl.appendChild(clonedTrack);
      }
      videoEl.src = vSrc;
      videoEl.playbackRate = rate;
      videoEl.muted = muted;
      videoEl.volume = volume;
      const lbTracks = videoEl.textTracks || [];
      for (
        let i = 0;
        i < inlineTrackModes.length && i < lbTracks.length;
        i += 1
      ) {
        try {
          lbTracks[i].mode = inlineTrackModes[i];
        } catch (_) {}
      }
      rawLink.href = vSrc;
      rawLink.hidden = !vSrc;

      pendingVideoMetaHandler = function () {
        pendingVideoMetaHandler = null;
        activeVideoReady = true;
        if (resumeAt > 0 && resumeAt < (videoEl.duration || Infinity)) {
          try {
            videoEl.currentTime = resumeAt;
          } catch (_) {}
        }
        updateVideoDimensions();
        videoEl.play().catch(function () {});
      };
      videoEl.addEventListener("loadedmetadata", pendingVideoMetaHandler, {
        once: true,
      });
      syncCardGeometry();
    } else if (item.kind === "svg") {
      const dims = parseSvgDimensions(item.svg);
      nativeWidth = dims.w;
      nativeHeight = dims.h;
      dimsEl.textContent = `Vector SVG (${dims.w} × ${dims.h})`;
      dimsEl.hidden = false;
      rawLink.hidden = true;

      const cloned = item.svg.cloneNode(true);
      namespaceSvgIds(cloned);
      cloned.classList.remove("ph-lightbox-trigger");
      cloned.removeAttribute("tabindex");
      cloned.removeAttribute("aria-haspopup");
      cloned.setAttribute("role", "img");
      cloned.removeAttribute("width");
      cloned.removeAttribute("height");
      cloned.style.width = "100%";
      cloned.style.height = "100%";
      cloned.style.display = "block";
      svgWrapEl.appendChild(cloned);
      svgWrapEl.hidden = false;
      syncCardGeometry();
    }
  }

  function step(delta) {
    if (items.length < 2) return;
    currentIndex = (currentIndex + delta + items.length) % items.length;
    renderCurrent();
  }

  function openAt(index, triggerEl, startFullscreen) {
    if (!items.length) items = collectItems();
    if (!items.length) return;
    currentIndex = Math.max(0, Math.min(index, items.length - 1));
    returnFocusEl = triggerEl || items[currentIndex].el;
    ownsFullscreen = false;
    maximizedFallback = false;

    const el = ensureOverlay();
    el.hidden = false;
    for (const cand of items) {
      if (cand.kind === "video" && cand.el && !cand.el.paused) {
        cand.el.pause();
      }
    }
    setBackgroundInert(true);
    document.documentElement.classList.add("ph-lightbox-open");
    if (startFullscreen) {
      requestOverlayFullscreen();
    }
    renderCurrent();
    requestAnimationFrame(function () {
      syncCardGeometry();
      if (closeBtn) closeBtn.focus({ preventScroll: true });
    });
  }

  function closeLightbox() {
    if (!overlay || overlay.hidden) return;
    renderSeq += 1;
    activeImageSeq = 0;
    releaseActiveVideo();
    if (ownsFullscreen || isFullscreenActive()) {
      ownsFullscreen = false;
      document.exitFullscreen().catch(function () {});
    }
    maximizedFallback = false;
    overlay.hidden = true;
    setBackgroundInert(false);
    overlay.classList.remove("is-fullscreen", "is-zoomed");
    document.documentElement.classList.remove("ph-lightbox-open");
    zoomMode = "fit";
    if (returnFocusEl && typeof returnFocusEl.focus === "function") {
      returnFocusEl.focus({ preventScroll: true });
    }
    returnFocusEl = null;
  }

  function attachExpandPill(container, label, onActivate, onFull) {
    if (!container || container.querySelector(".ph-expand-toolbar")) return;
    const bar = document.createElement("div");
    bar.className = "ph-expand-toolbar";
    const popBtn = document.createElement("button");
    popBtn.type = "button";
    popBtn.className = "ph-expand-pill";
    popBtn.textContent = label;
    popBtn.addEventListener("click", function (ev) {
      ev.preventDefault();
      ev.stopPropagation();
      onActivate(popBtn, false);
    });
    bar.appendChild(popBtn);

    if (onFull) {
      const fsBtn = document.createElement("button");
      fsBtn.type = "button";
      fsBtn.className = "ph-expand-pill ph-expand-pill-accent";
      fsBtn.textContent = "⛶ Fullscreen";
      fsBtn.addEventListener("click", function (ev) {
        ev.preventDefault();
        ev.stopPropagation();
        onFull(fsBtn, true);
      });
      bar.appendChild(fsBtn);
    }
    container.insertBefore(bar, container.firstChild);
  }

  function bindAll() {
    items = collectItems();
    items.forEach(function (item, index) {
      const el = item.el;
      if (el.dataset.phLightboxBound === "1") return;
      el.dataset.phLightboxBound = "1";

      function activate(trigger, startFull) {
        const currentIdx = items.findIndex(function (candidate) {
          return candidate.el === el;
        });
        if (currentIdx < 0) return;
        openAt(currentIdx, trigger || el, startFull);
      }

      if (item.kind === "image") {
        el.classList.add("ph-lightbox-trigger");
        if (!el.hasAttribute("tabindex")) el.setAttribute("tabindex", "0");
        el.setAttribute("role", "button");
        el.setAttribute("aria-haspopup", "dialog");
        if (!el.getAttribute("title")) {
          el.setAttribute(
            "title",
            "Click to expand full-screen & inspect 1:1 pixels"
          );
        }
        const figure = el.closest("figure, .quarto-figure");
        if (figure) {
          figure.classList.add("ph-has-lightbox");
          attachExpandPill(
            figure,
            "⤢ Expand / 1:1 Zoom",
            activate,
            activate
          );
        }
        el.addEventListener("click", function (ev) {
          ev.preventDefault();
          activate(el, false);
        });
        el.addEventListener("keydown", function (ev) {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            activate(el, false);
          }
        });
      } else if (item.kind === "video") {
        el.addEventListener("play", function () {
          for (const cand of items) {
            if (cand.kind === "video" && cand.el !== el && !cand.el.paused) {
              cand.el.pause();
            }
          }
        });
        const frame = el.closest(".ph-video-frame") || el.parentElement;
        if (frame) {
          frame.classList.add("ph-has-lightbox");
          attachExpandPill(
            frame,
            "⤢ Theater / Zoom UI",
            activate,
            activate
          );
        }
      } else if (item.kind === "svg") {
        el.classList.add("ph-has-lightbox");
        attachExpandPill(
          el,
          "⤢ Pop Out Diagram",
          activate,
          activate
        );
        const desktopSvg =
          el.querySelector(".ph-diagram-desktop svg") || item.svg;
        if (desktopSvg) {
          desktopSvg.classList.add("ph-lightbox-trigger");
          desktopSvg.setAttribute("tabindex", "0");
          desktopSvg.setAttribute("role", "button");
          desktopSvg.setAttribute("aria-haspopup", "dialog");
          desktopSvg.addEventListener("click", function (ev) {
            if (ev.target && ev.target.closest && ev.target.closest("a[href]"))
              return;
            ev.preventDefault();
            activate(desktopSvg, false);
          });
          desktopSvg.addEventListener("keydown", function (ev) {
            if (ev.key === "Enter" || ev.key === " ") {
              ev.preventDefault();
              activate(desktopSvg, false);
            }
          });
        }
      }
    });
  }

  function init() {
    bindAll();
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
