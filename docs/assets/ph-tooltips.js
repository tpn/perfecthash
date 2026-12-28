// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Shared accessible dotted-underline technical term popover controller for the
// PerfectHash User Guide (desktop hover, keyboard focus/Enter/Escape, mobile tap).

(function () {
  "use strict";

  // Research pages can include this controller alongside the site header.
  if (globalThis.PerfectHashTooltips?.hydrate) return;

  const registry = Object.create(null);
  let initialized = false;
  let popover = null;
  let activeTrigger = null;
  let hideTimer = null;
  let lastTouchTs = 0;

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function clearHideTimer() {
    if (hideTimer) {
      clearTimeout(hideTimer);
      hideTimer = null;
    }
  }

  function closePopover() {
    clearHideTimer();
    if (activeTrigger) {
      activeTrigger.dataset.phPinned = "0";
      activeTrigger.setAttribute("aria-expanded", "false");
      activeTrigger.removeAttribute("aria-describedby");
      activeTrigger = null;
    }
    if (popover) {
      popover.remove();
      popover = null;
    }
  }

  function positionPopover(trigger) {
    if (!popover || !trigger || !trigger.isConnected) {
      closePopover();
      return;
    }
    const margin = 12;
    const vw = document.documentElement.clientWidth || window.innerWidth;
    const vh = window.innerHeight;
    const rect = trigger.getBoundingClientRect();
    const popRect = popover.getBoundingClientRect();

    // If the split-pane document reader is open on desktop, keep tooltips from
    // straddling the iframe boundary so mouse hover stays responsive.
    let maxRight = vw - margin;
    const readerPane = document.getElementById("ph-source-reader");
    if (
      readerPane &&
      !readerPane.hidden &&
      !document.body.classList.contains("ph-reader-closed") &&
      window.innerWidth > 1050
    ) {
      const readerRect = readerPane.getBoundingClientRect();
      if (rect.right <= readerRect.left && readerRect.left > popRect.width + margin * 2) {
        maxRight = Math.min(maxRight, readerRect.left - margin);
      }
    }

    let left = rect.left + rect.width / 2 - popRect.width / 2;
    left = Math.max(margin, Math.min(left, maxRight - popRect.width));

    let top = rect.bottom + 10;
    if (
      top + popRect.height > vh - margin &&
      rect.top - popRect.height - 10 >= margin
    ) {
      top = rect.top - popRect.height - 10;
    } else if (top + popRect.height > vh - margin) {
      top = Math.max(margin, vh - popRect.height - margin);
    }

    popover.style.left = `${Math.round(left)}px`;
    popover.style.top = `${Math.round(top)}px`;
  }

  function openPopover(trigger) {
    const key = trigger.getAttribute("data-ph-tip");
    const spec = key ? registry[key] : null;
    if (!spec) return;

    clearHideTimer();
    if (activeTrigger === trigger && popover) {
      positionPopover(trigger);
      return;
    }
    closePopover();

    activeTrigger = trigger;
    const popId = `ph-tip-pop-${key}`;
    trigger.setAttribute("aria-expanded", "true");
    trigger.setAttribute("aria-describedby", popId);

    popover = document.createElement("div");
    popover.id = popId;
    popover.className = "ph-tip-popover";
    popover.setAttribute("role", "dialog");
    popover.setAttribute("aria-label", spec.title);
    popover.innerHTML = `
      <div class="ph-tip-header">
        <div>
          <span class="ph-tip-eyebrow">${escapeHtml(spec.eyebrow || "Plain-English Guide")}</span>
          <h4 class="ph-tip-title">${escapeHtml(spec.title)}</h4>
        </div>
        <button type="button" class="ph-tip-close" aria-label="Close explanation">&times;</button>
      </div>
      <div class="ph-tip-body">${spec.html}</div>
    `;
    document.body.appendChild(popover);
    positionPopover(trigger);

    const closeBtn = popover.querySelector(".ph-tip-close");
    if (closeBtn) {
      closeBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        closePopover();
      });
    }
    popover.addEventListener("mouseenter", clearHideTimer);
    popover.addEventListener("mouseleave", () => {
      if (Date.now() - lastTouchTs < 600) return;
      if (activeTrigger && activeTrigger.dataset.phPinned === "1") return;
      hideTimer = setTimeout(closePopover, 150);
    });
  }

  function hydrate(root = document) {
    function upgrade(trigger) {
      if (!registry[trigger.getAttribute("data-ph-tip")]) return;
      trigger.classList.add("ph-term-tip");
      trigger.setAttribute("role", "button");
      trigger.setAttribute("tabindex", "0");
      trigger.setAttribute("aria-expanded", String(trigger === activeTrigger));
    }

    if (root.matches?.("[data-ph-tip]")) upgrade(root);
    root.querySelectorAll("[data-ph-tip]").forEach(upgrade);
  }

  function triggerFor(target) {
    // Keep native link navigation and keyboard behavior inside explanations.
    if (popover?.contains(target)) return null;
    const trigger = target.closest?.("[data-ph-tip]");
    return trigger && registry[trigger.getAttribute("data-ph-tip")] ? trigger : null;
  }

  function ensureListeners() {
    if (initialized) return;
    initialized = true;

    document.addEventListener(
      "touchstart",
      (ev) => {
        const trigger = triggerFor(ev.target);
        if (trigger) {
          lastTouchTs = Date.now();
        }
      },
      { passive: true }
    );

    document.addEventListener("mouseover", (ev) => {
      if (Date.now() - lastTouchTs < 600) return;
      const trigger = triggerFor(ev.target);
      if (!trigger) return;
      if (
        activeTrigger &&
        activeTrigger !== trigger &&
        activeTrigger.dataset.phPinned === "1"
      ) {
        return;
      }
      openPopover(trigger);
    });

    document.addEventListener("mouseout", (ev) => {
      if (Date.now() - lastTouchTs < 600) return;
      const trigger = triggerFor(ev.target);
      if (!trigger || trigger !== activeTrigger) return;
      if (ev.relatedTarget && trigger.contains(ev.relatedTarget)) return;
      if (popover && ev.relatedTarget && popover.contains(ev.relatedTarget)) {
        return;
      }
      if (trigger.dataset.phPinned === "1") return;
      clearHideTimer();
      hideTimer = setTimeout(closePopover, 160);
    });

    document.addEventListener("focusin", (ev) => {
      if (Date.now() - lastTouchTs < 600) return;
      const trigger = triggerFor(ev.target);
      if (!trigger) return;
      openPopover(trigger);
    });

    document.addEventListener("focusout", (ev) => {
      const trigger = triggerFor(ev.target);
      if (!trigger || trigger !== activeTrigger) return;
      if (trigger.dataset.phPinned === "1") return;
      if (popover && ev.relatedTarget && popover.contains(ev.relatedTarget)) {
        return;
      }
      hideTimer = setTimeout(closePopover, 120);
    });

    document.addEventListener("click", (ev) => {
      const trigger = triggerFor(ev.target);
      if (trigger) {
        ev.preventDefault();
        ev.stopPropagation();
        if (activeTrigger === trigger && popover) {
          if (
            Date.now() - lastTouchTs < 600 ||
            trigger.dataset.phPinned === "1"
          ) {
            trigger.dataset.phPinned = "0";
            closePopover();
          } else {
            trigger.dataset.phPinned = "1";
          }
        } else {
          trigger.dataset.phPinned = "1";
          openPopover(trigger);
        }
        return;
      }
      if (!popover) return;
      if (popover.contains(ev.target)) return;
      closePopover();
    });

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && popover) {
        closePopover();
        return;
      }
      const trigger = triggerFor(ev.target);
      if (trigger && (ev.key === "Enter" || ev.key === " ")) {
        ev.preventDefault();
        ev.stopPropagation();
        if (activeTrigger === trigger && popover) {
          closePopover();
        } else {
          trigger.dataset.phPinned = "1";
          openPopover(trigger);
        }
      }
    });

    window.addEventListener(
      "scroll",
      () => {
        if (popover && activeTrigger) {
          positionPopover(activeTrigger);
        }
      },
      { passive: true }
    );

    window.addEventListener("resize", () => {
      if (popover && activeTrigger) {
        positionPopover(activeTrigger);
      }
    });
  }

  function register(entries) {
    if (!entries || typeof entries !== "object") return;
    for (const [key, spec] of Object.entries(entries)) {
      if (spec && typeof spec === "object" && spec.title && spec.html) {
        registry[key] = spec;
      }
    }
    if (typeof document === "undefined") return;
    ensureListeners();
    if (document.readyState !== "loading") hydrate();
  }

  function renderTipSpan(tipKey, label, extraClass = "") {
    const cls = extraClass ? `ph-term-tip ${extraClass}` : "ph-term-tip";
    return `<span role="button" tabindex="0" class="${escapeHtml(
      cls
    )}" data-ph-tip="${escapeHtml(tipKey)}" aria-expanded="false">${escapeHtml(
      label
    )}</span>`;
  }

  globalThis.PerfectHashTooltips = {
    register,
    hydrate,
    renderTipSpan,
    close: closePopover,
    getRegistry: () => ({ ...registry }),
  };

  if (typeof document !== "undefined" && document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => hydrate(), { once: true });
  } else if (globalThis.PERFECTHASH_GLOSSARY_TOOLTIPS) {
    register(globalThis.PERFECTHASH_GLOSSARY_TOOLTIPS);
  }
})();
