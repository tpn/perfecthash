// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";

export function usePlatform() {
  const [platformInfo, setPlatformInfo] = useState(null);
  const [platformError, setPlatformError] = useState("");
  const [attempt, setAttempt] = useState(0);

  const retryPlatform = () => {
    setPlatformError("");
    setAttempt((current) => current + 1);
  };

  useEffect(() => {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 8000);
    let active = true;
    const fetchPlatform = async () => {
      try {
        const response = await fetch("/api/platform", { signal: controller.signal });
        if (!response.ok) throw new Error();
        const info = await response.json();
        if (typeof info?.platform !== "string" || !info.platform) throw new Error();
        if (active) setPlatformInfo(info);
      } catch {
        if (active) setPlatformError("Local runner unavailable. Start npm run dev:full in ui/.");
      } finally {
        clearTimeout(timeout);
      }
    };
    fetchPlatform();
    return () => {
      active = false;
      clearTimeout(timeout);
      controller.abort();
    };
  }, [attempt]);

  const windows = platformInfo ? platformInfo.platform === "win32" : /^Win/.test(navigator.platform);
  const pending = !platformInfo && !platformError;
  return { platformInfo, platformError, windows, pending, retryPlatform };
}
