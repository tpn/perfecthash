// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// A failed write can leave older settings readable. Keep the current
// selection across Build, Test and Create in this tab until a reload.
let localSelection;

export function loadSettings(fallback = { buildDir: "build", profiles: {} }) {
  if (localSelection) return localSelection;
  try {
    const buildDir = window.localStorage.getItem("perfecthash.buildDir") || "build";
    const legacy = window.localStorage.getItem("perfecthash.buildConfig");
    const profiles = JSON.parse(window.localStorage.getItem("perfecthash.buildProfiles") || "{}");
    return { buildDir, legacy, profiles: profiles ?? {} };
  } catch {
    return fallback;
  }
}

export function saveSettings(selection, profilesChanged) {
  if (!localSelection) {
    try {
      if (profilesChanged) {
        window.localStorage.setItem("perfecthash.buildProfiles", JSON.stringify(selection.profiles));
        window.localStorage.removeItem("perfecthash.buildConfig");
      }
      window.localStorage.setItem("perfecthash.buildDir", selection.buildDir);
      return;
    } catch {
      // The browser may have disabled storage or exhausted its quota.
    }
  }
  localSelection = { ...selection, buildDir: selection.buildDir || "build" };
}
