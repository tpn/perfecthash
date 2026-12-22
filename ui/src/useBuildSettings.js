// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";
import { buildDirectoryKey } from "./command.js";

function loadSettings(windows) {
  let buildDir = "build";
  try {
    buildDir = window.localStorage.getItem("perfecthash.buildDir") || buildDir;
    const profiles = JSON.parse(window.localStorage.getItem("perfecthash.buildProfiles") || "{}");
    // The old global configuration belongs only to the last selected tree.
    const key = buildDirectoryKey(buildDir, windows);
    const legacy = window.localStorage.getItem("perfecthash.buildConfig");
    if (legacy && !profiles[key]?.config) {
      profiles[key] = { ...profiles[key], config: legacy };
    }
    return { buildDir, profiles: profiles ?? {} };
  } catch {
    return { buildDir, profiles: {} };
  }
}

export function useBuildSettings(windows) {
  const [{ buildDir, profiles }, setBuild] = useState(() => loadSettings(windows));
  const key = buildDirectoryKey(buildDir, windows);
  const settings = profiles[key] ?? {};
  const buildConfig = settings.config || "Release";

  const setBuildDir = (dir) => setBuild((current) => ({ ...current, buildDir: dir }));
  const updateSettings = (changes) => setBuild((current) => ({
    ...current,
    profiles: {
      ...current.profiles,
      [key]: { ...current.profiles[key], ...changes }
    }
  }));

  useEffect(() => {
    try {
      window.localStorage.setItem("perfecthash.buildDir", buildDir);
      window.localStorage.setItem("perfecthash.buildProfiles", JSON.stringify(profiles));
      window.localStorage.setItem("perfecthash.buildConfig", buildConfig);
    } catch {
      // Local storage is optional.
    }
  }, [buildDir, profiles, buildConfig]);

  return {
    buildDir, setBuildDir, settings, updateSettings, buildConfig,
    setBuildConfig: (config) => updateSettings({ config })
  };
}
