// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "@playwright/test";
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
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

function readSession(page, id) {
  return page.evaluate((id) => new Promise((resolve, reject) => {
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
}

test("a reconnected terminal receives the retained output once", async ({ page, request }) => {
  await page.goto("/");
  const response = await request.post("/api/terminal/start", {
    data: { command: "cmake", args: ["-E", "echo", "terminal-replay"] }
  });
  expect(response.ok()).toBe(true);
  const { id } = await response.json();
  expect(await readSession(page, id)).toBe("terminal-replay");
  expect(await readSession(page, id)).toBe("terminal-replay");
  expect(await readSession(page, id)).toBe("terminal-replay");
});

test("the runner rejects duplicate or malformed launch IDs", async ({ request }) => {
  const data = { command: "cmake", args: ["--version"] };
  const start = (id) => request.post("/api/terminal/start", { data: { ...data, id } });
  expect((await start("invalid-id")).status()).toBe(400);
  const id = crypto.randomUUID();
  expect((await start(id)).status()).toBe(200);
  expect((await start(id)).status()).toBe(409);
});

test("a large terminal replay retains the last diagnostic within one MiB", async ({ page, request }) => {
  await page.goto("/");
  const dir = await mkdtemp(join(tmpdir(), "ph-terminal-"));
  try {
    const file = join(dir, "transcript.txt");
    await writeFile(file, "first-line\n" + "λ".repeat(600000) + "\nlast-line\n");
    const response = await request.post("/api/terminal/start", {
      data: { command: "cmake", args: ["-E", "cat", file] }
    });
    expect(response.ok()).toBe(true);
    const { id } = await response.json();
    await readSession(page, id);
    const replay = await readSession(page, id);
    expect(Buffer.byteLength(replay)).toBeLessThanOrEqual(1024 * 1024);
    expect(replay.startsWith("[earlier terminal output truncated]")).toBe(true);
    expect(replay.includes("first-line")).toBe(false);
    expect(replay.includes("\uFFFD")).toBe(false);
    expect(replay.endsWith("last-line")).toBe(true);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("terminal input requires the current one-use prompt and is never replayed", async ({ page, request }) => {
  test.skip(process.platform === "win32", "Synthetic PTY prompts use POSIX sh.");
  await page.goto("/");
  // Simulate two prompts without invoking a privileged command or reading secrets.
  const response = await request.post("/api/terminal/start", {
    data: {
      command: "sh",
      args: ["-c", 'stty -echo && printf "Password:" && read -r line && ' +
        '[ "$line" = marker ] && printf "Password:" && read -r line'],
      allowSudo: true
    }
  });
  expect(response.ok()).toBe(true);
  const { id } = await response.json();
  const submit = async (promptId, input = "marker") =>
    (await request.post("/api/terminal/input", { data: { id, promptId, input } })).status();
  try {
    expect(await submit()).toBe(409);
    await page.evaluate((id) => {
      window.promptIds = [];
      window.promptStream = new EventSource("/api/terminal/stream/" + id);
      window.promptStream.addEventListener("sudo", (event) => {
        window.promptIds.push(JSON.parse(event.data).promptId);
      });
    }, id);
    const prompts = () => page.evaluate(() => window.promptIds);
    await expect.poll(prompts).toHaveLength(1);
    const [first] = await prompts();
    expect(await submit("wrong-token")).toBe(409);
    expect(await submit(first, "a\nb")).toBe(400);
    expect(await submit(first, "a\rb")).toBe(400);
    expect(await submit(first)).toBe(200);
    await expect.poll(prompts).toHaveLength(2);
    const [, second] = await prompts();
    expect(second).not.toBe(first);
    expect(await submit(first)).toBe(409);

    const replayed = await page.evaluate((id) => new Promise((resolve, reject) => {
      window.promptStream.close();
      const stream = new EventSource("/api/terminal/stream/" + id);
      let count = 0;
      stream.addEventListener("sudo", () => count++);
      stream.addEventListener("status", () => {
        stream.close();
        resolve(count);
      });
      stream.onerror = () => {
        stream.close();
        reject(new Error("Could not reconnect to synthetic terminal."));
      };
      stream.onopen = () => fetch("/api/terminal/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id })
      });
    }), id);
    expect(replayed).toBe(0);
    expect(await submit(second)).toBe(409);
  } finally {
    await request.post("/api/terminal/stop", { data: { id } });
  }
});
