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
  const select = (dir, changes, saved = loadSettings(selection)) => {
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
    saveSettings(updated, Boolean(changes || saved.legacy));
    setSelection(updated);
  };

  // Don't overwrite a newer selection while CMake was running.
  const rememberGenerator = (generator) => {
    const saved = loadSettings(selection);
    const key = buildDirectoryKey(buildDir, windows);
    if (saved.buildDir === buildDir && !saved.profiles[key]?.generator) {
      select(buildDir, { generator }, saved);
    }
  };

  return {
    buildDir, settings, buildConfig, rememberGenerator, ...buildLayout(settings, windows),
    setBuildDir: (dir) => select(dir),
    updateSettings: (changes) => select(buildDir, changes),
    setBuildConfig: (config) => select(buildDir, { config })
  };
}
