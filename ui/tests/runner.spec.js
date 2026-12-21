// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "@playwright/test";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

test("runner rejects cross-origin requests and nonlocal Host headers", async ({ request }) => {
  const response = await request.post("/api/terminal/start", {
    headers: { Origin: "https://example.org" },
    data: {}
  });
  expect(response.status()).toBe(403);
  const port = process.env.PERFECTHASH_UI_SERVER_PORT || "7071";
  const direct = await request.get("http://127.0.0.1:" + port + "/api/platform", {
    headers: { Host: "example.org" }
  });
  expect(direct.status()).toBe(403);
});

for (const bulk of [false, true]) {
  const name = bulk ? "PerfectHashBulkCreate" : "PerfectHashCreate";
  test(name + " solves the bundled keys through the local runner", async ({ page }) => {
    const bin = process.env.PERFECTHASH_UI_CLI_DIR;
    test.skip(!bin, "Set PERFECTHASH_UI_CLI_DIR to a native CLI build.");
    const output = await mkdtemp(join(tmpdir(), "ph-ui-"));
    try {
      await page.goto("/user/create");
      if (bulk) await page.getByRole("button", { name: "Bulk Create" }).click();
      await page.getByLabel(bulk ? "Keys directory" : "Keys path")
        .fill(bulk ? "keys" : "keys/HologramWorld-31016.keys");
      await page.getByLabel("Output directory").fill(output);
      await page.getByLabel("Executable path").fill(join(bin, name));
      await page.getByLabel("Max concurrency").fill("1");
      await page.getByLabel("Artifacts").selectOption("--NoFileIo");
      if (bulk) {
        await page.getByLabel("Graph layout").selectOption("--UseFastRange");
        await page.getByLabel("Search objective").selectOption("HighestHardwareLocalityScore");
        await page.getByLabel("Initial table resizes").selectOption("1");
        await page.getByText("Advanced options").click();
        await page.getByLabel("Extra arguments")
          .fill("--Rng=Philox43210 --RngSeed=12345 --AttemptsBeforeTableResize=128");
      }
      await page.getByRole("button", { name: "Run locally" }).click();
      await expect(page.getByRole("status")).toContainText("Process exit code 0", { timeout: 15000 });

      const files = await readdir(output);
      expect(files).toHaveLength(1);
      expect(files[0]).toMatch(bulk ? /BulkCreateBest_.*\.csv$/ : /TableCreate_.*\.csv$/);
      const csv = await readFile(join(output, files[0]), "utf8");
      expect(csv).toContain(",HologramWorld_31016,31016,");
      expect(csv).toContain(",S_OK,");
      if (bulk) expect(csv).toContain(",HighestHardwareLocalityScore,");
    } finally {
      await rm(output, { recursive: true, force: true });
    }
  });
}

test("a reconnected terminal receives the retained output once", async ({ page, request }) => {
  await page.goto("/");
  const response = await request.post("/api/terminal/start", {
    data: { command: "cmake", args: ["-E", "echo", "terminal-replay"] }
  });
  expect(response.ok()).toBe(true);
  const { id } = await response.json();
  const readSession = () => page.evaluate((id) => new Promise((resolve, reject) => {
    const stream = new EventSource("/api/terminal/stream/" + id);
    let output = "";
    stream.addEventListener("output", (event) => {
      output += JSON.parse(event.data).chunk;
    });
    stream.addEventListener("status", (event) => {
      const status = JSON.parse(event.data);
      if (status.state !== "exit") return;
      stream.close();
      if (status.ok) resolve(output.trim());
      else reject(new Error("Terminal command failed."));
    });
    stream.onerror = () => {
      stream.close();
      reject(new Error("Could not read terminal stream."));
    };
  }), id);
  expect(await readSession()).toBe("terminal-replay");
  expect(await readSession()).toBe("terminal-replay");
  expect(await readSession()).toBe("terminal-replay");
});
