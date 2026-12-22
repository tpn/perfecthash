// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";
import { buildDirectoryKey, buildLayout } from "./command.js";

function loadSettings(fallback) {
  try {
    const buildDir = window.localStorage.getItem("perfecthash.buildDir") || "build";
    const legacy = window.localStorage.getItem("perfecthash.buildConfig");
    const profiles = JSON.parse(window.localStorage.getItem("perfecthash.buildProfiles") || "{}");
    return { buildDir, legacy, profiles: profiles ?? {} };
  } catch {
    return fallback;
  }
}

export function useBuildSettings(windows) {
  const [selection, setSelection] = useState(() => loadSettings({ buildDir: "build", profiles: {} }));
  const { buildDir, profiles, legacy } = selection;
  const settings = profiles[buildDirectoryKey(buildDir, windows)] ?? {};
  const buildConfig = settings.config || legacy || "Release";

  useEffect(() => {
    const syncProfile = (event) => {
      if (event.key !== "perfecthash.buildProfiles") return;
      setSelection((current) => {
        if (current.localOnly) return current;
        // Follow edits to this tree without switching to the other tab's directory.
        return { ...loadSettings(current), buildDir: current.buildDir };
      });
    };
    window.addEventListener("storage", syncProfile);
    return () => window.removeEventListener("storage", syncProfile);
  }, []);

  const select = (dir, changes) => {
    // Another tab may have configured this tree since this page opened.
    const saved = selection.localOnly ? selection : loadSettings(selection);
    const next = { ...saved.profiles };
    if (saved.legacy) {
      // Migrate only the last directory. Use the detected runner platform
      // when choosing its key, not the browser default at mount time.
      const previous = buildDirectoryKey(saved.buildDir, windows);
      next[previous] = { config: saved.legacy, ...next[previous] };
    }
    if (changes) {
      const key = buildDirectoryKey(dir, windows);
      next[key] = { ...next[key], ...changes };
    }
    const updated = { buildDir: dir, profiles: next };
    if (selection.localOnly) return setSelection({ ...updated, localOnly: true });
    try {
      if (changes || saved.legacy) {
        window.localStorage.setItem("perfecthash.buildProfiles", JSON.stringify(next));
        window.localStorage.removeItem("perfecthash.buildConfig");
      }
      window.localStorage.setItem("perfecthash.buildDir", dir);
    } catch {
      // A quota error can leave reads working but stale.
      updated.localOnly = true;
    }
    setSelection(updated);
  };

  return {
    buildDir, settings, buildConfig, ...buildLayout(settings, windows),
    setBuildDir: (dir) => select(dir),
    updateSettings: (changes) => select(buildDir, changes),
    setBuildConfig: (config) => select(buildDir, { config })
  };
}
