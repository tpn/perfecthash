// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Trent Nelson

// Count top-level visits only. Never load Google's script in a local preview.
if (typeof window !== "undefined" && location.origin === "https://perfecthash.trent.me" && window.top === window && !window.gtag) {
  const id = "G-NX516KK8TW";
  window.dataLayer = window.dataLayer || [];
  window.gtag = function () { window.dataLayer.push(arguments); };
  window.gtag("js", new Date());
  window.gtag("config", id);

  const script = document.createElement("script");
  script.async = true;
  script.src = `https://www.googletagmanager.com/gtag/js?id=${id}`;
  document.head.append(script);
}
