// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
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

function npm(args, dir = cwd) {
  execFileSync("npm", args, { cwd: dir, shell: process.platform === "win32" });
}
npm(["pack", "--silent", root]);
npm(["install", "--offline", "--no-audit", "--ignore-scripts", "./perfecthash-1.0.0.tgz"]);

test("the tarball includes notices and TypeScript declarations", () => {
  const pkg = join(cwd, "node_modules/perfecthash");
  for (const file of ["LICENSE", "THIRD-PARTY-NOTICES.md"]) {
    assert.deepEqual(readFileSync(join(pkg, file)), readFileSync(join(root, "..", file)));
  }
  assert.match(readFileSync(join(pkg, "src/index.d.ts"), "utf8"), /PerfectHashWasmTable/);
});

// Resolve the public exports from the installed tarball in the temp project.
await import(pathToFileURL(join(cwd, "consumer.test.mjs")));
