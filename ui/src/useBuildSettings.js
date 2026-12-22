// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";
import { loadSettings, saveSettings } from "./buildSettings.js";
import { buildDirectoryKey, buildLayout } from "./command.js";

export function useBuildSettings(windows) {
  const [selection, setSelection] = useState(loadSettings);
  const { buildDir, profiles, legacy } = selection;
  const settings = profiles[buildDirectoryKey(buildDir, windows)] ?? {};
  const buildConfig = settings.config || legacy || "Release";

  useEffect(() => {
    const syncProfile = (event) => {
      if (event.key !== "perfecthash.buildProfiles") return;
      setSelection((current) => {
        // Follow edits to this tree without switching to the other tab's directory.
        return { ...loadSettings(current), buildDir: current.buildDir };
      });
    };
    window.addEventListener("storage", syncProfile);
    return () => window.removeEventListener("storage", syncProfile);
  }, []);

  // Another tab may have configured this tree since this page opened.
  const select = (dir, changes, confirmGenerator = false) => {
    const saved = loadSettings(selection);
    const next = { ...saved.profiles };
    if (saved.legacy) {
      // Migrate only the last directory. Use the detected runner platform
      // when choosing its key, not the browser default at mount time.
      const previous = buildDirectoryKey(saved.buildDir, windows);
      next[previous] = { config: saved.legacy, ...next[previous] };
    }
    if (changes) {
      const key = buildDirectoryKey(dir, windows);
      if (confirmGenerator && next[key]?.generator) return;
      next[key] = { ...next[key], ...changes };
    }
    // A late Configure result belongs to its original tree. Preserve both
    // the last persisted directory and the one displayed in this tab.
    const updated = { buildDir: confirmGenerator ? saved.buildDir : dir, profiles: next };
    saveSettings(updated, Boolean(changes || saved.legacy));
    setSelection((current) => confirmGenerator ? { ...updated, buildDir: current.buildDir } : updated);
  };

  return {
    buildDir, settings, buildConfig, ...buildLayout(settings, windows),
    rememberGenerator: (generator) => select(buildDir, { generator }, true),
    setBuildDir: (dir) => select(dir),
    updateSettings: (changes) => select(buildDir, changes),
    setBuildConfig: (config) => select(buildDir, { config })
  };
}
