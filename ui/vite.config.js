// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import { readFileSync } from "node:fs";
import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

const parseAllowedHosts = (value) => {
  if (!value) return undefined;
  if (value === "all") return true;
  const hosts = value
    .split(",")
    .map((entry) => entry.trim())
    .filter(Boolean);
  return hosts.length ? hosts : undefined;
};

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const allowedHosts =
    parseAllowedHosts(env.PERFECTHASH_UI_ALLOWED_HOSTS) ||
    parseAllowedHosts(env.VITE_ALLOWED_HOSTS);

  return {
    plugins: [
      react(),
      {
        name: "perfecthash-notices",
        generateBundle() {
          for (const fileName of ["LICENSE", "THIRD-PARTY-NOTICES.md"]) {
            this.emitFile({
              type: "asset",
              fileName,
              source: readFileSync(new URL(`../${fileName}`, import.meta.url))
            });
          }
        }
      }
    ],
    server: {
      host: "127.0.0.1",
      allowedHosts,
      proxy: {
        "/api": {
          target: "http://127.0.0.1:" + (env.PERFECTHASH_UI_SERVER_PORT || "7071"),
          // Even if Vite is explicitly shared, keep the shell runner local.
          bypass(req) {
            if (!["127.0.0.1", "::1", "::ffff:127.0.0.1"].includes(req.socket.remoteAddress)) {
              return false;
            }
          }
        }
      }
    },
    test: {
      globals: true,
      environment: "jsdom",
      setupFiles: "./src/setupTests.js",
      css: true,
      exclude: ["tests/**", "**/node_modules/**", "**/dist/**"]
    }
  };
});
