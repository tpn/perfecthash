// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./tests",
  timeout: 30_000,
  retries: process.env.CI ? 2 : 0,
  use: {
    baseURL: "http://127.0.0.1:4173"
  },
  webServer: [
    {
      command: "npm run server",
      url: "http://127.0.0.1:" + (process.env.PERFECTHASH_UI_SERVER_PORT || "7071") + "/api/health",
      reuseExistingServer: !process.env.CI
    },
    {
      command: "npm run dev -- --host 127.0.0.1 --port 4173",
      url: "http://127.0.0.1:4173",
      reuseExistingServer: !process.env.CI
    }
  ]
});
