// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0
//
// Local viewer configuration for Mozilla PDF.js v6.4.299; upstream renderer and
// viewer modules remain unmodified.
(() => {
  function configure(event) {
    if (event.detail?.source !== window) return;
    const options = window.PDFViewerApplicationOptions;
    for (const [name, value] of Object.entries({
      disablePreferences: true,
      defaultUrl: "",
      defaultZoomValue: "page-width",
      sidebarViewOnLoad: 0,
      annotationEditorMode: -1,
      enableScripting: false,
      enableAltText: false,
      enableAltTextModelDownload: false,
      enableGuessAltText: false,
      enableNewAltTextWhenAddingImage: false,
      enableSignatureEditor: false,
      externalLinkTarget: 2,
    })) {
      options.set(name, value);
    }
  }
  document.addEventListener("webviewerloaded", configure);
  if (window.parent !== window) {
    try {
      window.parent.document.addEventListener("webviewerloaded", configure);
    } catch {
      /* PDF.js dispatches locally when the parent cannot be accessed. */
    }
  }
})();
