// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const cwd = mkdtempSync(join(tmpdir(), "perfecthash-consumer-"));
after(() => rmSync(cwd, { recursive: true, force: true }));
cpSync(join(root, "tests/consumer"), cwd, { recursive: true });
writeFileSync(join(cwd, "package.json"), '{"private":true,"type":"module"}');

const { version } = JSON.parse(readFileSync(join(root, "package.json"), "utf8"));
const shell = process.platform === "win32";
execFileSync("npm", ["pack", "--silent"], {
  cwd: root, shell, env: { ...process.env, npm_config_pack_destination: cwd },
});
execFileSync("npm", [
  "install", "--offline", "--no-audit", "--ignore-scripts", `./perfecthash-${version}.tgz`,
], { cwd, shell });

test("the tarball includes notices and TypeScript declarations", () => {
  const pkg = join(cwd, "node_modules/perfecthash");
  for (const file of ["LICENSE", "THIRD-PARTY-NOTICES.md"]) {
    assert.deepEqual(readFileSync(join(pkg, file)), readFileSync(join(root, "..", file)));
  }
  assert.deepEqual(
    readFileSync(join(pkg, "dist/perfecthash-core.wasm")),
    readFileSync(join(root, "prebuilt/perfecthash-core.wasm")),
  );
  assert.match(readFileSync(join(pkg, "src/index.d.ts"), "utf8"), /PerfectHashWasmTable/);
});

if (spawnSync("tsc", ["--version"], { shell }).status === 0) {
  test("type-check the installed package", () => {
    execFileSync("tsc", [
      "--noEmit", "--strict", "--target", "es2022", "--module", "nodenext", "check.mts",
    ], { cwd, shell, stdio: "inherit" });
  });
}

// Resolve the public exports from the installed tarball in the temp project.
await import(pathToFileURL(join(cwd, "consumer.test.mjs")));
