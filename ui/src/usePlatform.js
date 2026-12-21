// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";

export function usePlatform() {
  const [platformInfo, setPlatformInfo] = useState(null);
  const [platformError, setPlatformError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    const fetchPlatform = async () => {
      try {
        const response = await fetch("/api/platform", { signal });
        if (!response.ok) throw new Error();
        const info = await response.json();
        if (!signal.aborted) setPlatformInfo(info);
      } catch {
        if (!signal.aborted) setPlatformError("Local runner unavailable. Start npm run dev:full in ui/.");
      }
    };
    fetchPlatform();
    return () => controller.abort();
  }, []);

  const windows = platformInfo ? platformInfo.platform === "win32" : /^Win/.test(navigator.platform);
  return { platformInfo, platformError, windows };
}
