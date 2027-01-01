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

test("Create blocks copying and running an unbounded ranked search until a limit is added", async ({ page }) => {
  await page.goto("/user/create");
  await page.getByLabel("Keys path").fill("keys/HologramWorld-31016.keys");
  await page.getByLabel("Max solve attempts").clear();
  await page.getByText("Advanced options", { exact: true }).click();
  const extra = page.getByLabel("Extra arguments");
  const copy = page.getByRole("button", { name: "Copy command" });
  const run = page.getByRole("button", { name: "Run locally" });
  await expect(run).toBeEnabled();

  const search = "--FindBestGraph --BestCoverageType=HighestRank " +
    "--BestCoverageAttempts=1 --BestCoverageTargetValue=2";
  await extra.fill(search);
  await expect(copy).toBeDisabled();
  await expect(run).toBeDisabled();

  const bounded = search + " --MaxAttempts=64";
  await extra.fill(bounded);
  await expect(page.getByTestId("command-preview")).toContainText(bounded);
  await expect(copy).toBeEnabled();
  await expect(run).toBeEnabled();
});

test("Create checks hash flag order and binary compilation before copy or run", async ({ page }) => {
  await page.goto("/user/create");
  await page.getByLabel("Keys path").fill("keys/HologramWorld-31016.keys");
  await page.getByText("Advanced options", { exact: true }).click();
  const check = async (flags, enabled) => {
    await page.getByLabel("Extra arguments").fill(flags);
    await expect(page.getByRole("button", { name: "Copy command" })).toBeEnabled({ enabled });
    await expect(page.getByRole("button", { name: "Run locally" })).toBeEnabled({ enabled });
  };

  await check("", true);
  const original = "--DoNotHashAllKeysFirst --UseOriginalSeededHashRoutines";
  await check(original, false);
  await check(original + " --GraphImpl=1", true);
  await check("--DoNotHashAllKeysFirst --TryUseAvx2HashFunction", false);
  await check("--TryUseAvx2HashFunction --DoNotHashAllKeysFirst", true);

  await page.getByLabel("Artifacts").selectOption("--BinaryOnly");
  await check("--Compile", false);
  await check("--Compile --Jit", true);
});

test("PowerShell keeps Compile checked as the table compiler changes", async ({ page }) => {
  await page.goto("/user/create");
  await page.getByLabel("Command shell").selectOption("powershell");
  await page.getByLabel("Keys path").fill("keys/HologramWorld-31016.keys");
  await page.getByText("Advanced options", { exact: true }).click();
  const msbuild = "Compile outputs with MSBuild";
  await page.getByRole("checkbox", { name: msbuild }).check();
  const preview = page.getByTestId("command-preview");
  await expect(preview).toContainText("--Compile");
  for (const [flag, name] of [
    ["--JitRawDog", "Compile in memory with RawDog JIT"],
    ["--JitMaxIsa=Auto", "Compile in memory with LLVM JIT"],
    ["--TryUseJitHashFunction", msbuild]
  ]) {
    await page.getByLabel("Extra arguments").fill(flag);
    await expect(page.getByRole("checkbox", { name })).toBeChecked();
    await expect(preview).toContainText("--Compile " + flag);
    await expect(page.getByRole("button", { name: "Copy command" })).toBeEnabled();
  }
});

for (const mode of ["create", "bulk", "tuned"]) {
  const bulk = mode === "bulk";
  const tuned = mode === "tuned";
  const name = bulk ? "PerfectHashBulkCreate" : "PerfectHashCreate";
  test(`${name} solves the bundled keys through the local runner (${mode})`, async ({ page }) => {
    const bin = process.env.PERFECTHASH_UI_CLI_DIR;
    test.skip(!bin, "Set PERFECTHASH_UI_CLI_DIR to a native CLI build.");
    const output = await mkdtemp(join(tmpdir(), "ph-ui-"));
    try {
      await page.goto("/user/create");
      if (bulk) await page.getByRole("button", { name: "Bulk Create" }).click();
      await page.getByLabel(bulk ? "Keys directory" : "Keys path")
        .fill(bulk ? "keys/" : "keys/HologramWorld-31016.keys");
      await page.getByLabel("Output directory").fill(output + "/");
      const report = join(output, "results.jsonl");
      await page.getByLabel("JSONL output").fill(report);
      await page.getByLabel("Executable path").fill(join(bin, name));
      await page.getByLabel("Max concurrency").fill("1");
      await page.getByLabel("Artifacts").selectOption("--NoFileIo");
      if (bulk || tuned) {
        await page.getByLabel("Graph layout").selectOption("--UseFastRange");
        if (tuned) {
          await page.getByLabel("Asymmetry preset").selectOption("Auto");
          await page.getByLabel("Cache skew").selectOption("--UseCacheSkew");
          await page.getByLabel("CPU tuning").selectOption("--TuneBestGraph");
          await page.getByLabel("Search objective").selectOption("HighestEndpointReadConcentration");
          await page.getByLabel("Probe order").selectOption("Random");
          await page.getByLabel("Shortlist size").selectOption("5");
          await page.getByLabel("Simulated data TLB entries").fill("128");
          await page.getByLabel("Keys subset").fill("0,1,2,777");
        } else {
          await page.getByLabel("Search objective").selectOption("HighestHardwareLocalityScore");
        }
        await page.getByText("Advanced options", { exact: true }).click();
        await page.getByLabel("Extra arguments")
          .fill("--Rng=Philox43210 --RngSeed=12345");
      }
      const preview = page.getByTestId("command-preview");
      await expect(preview).toContainText("Chm01 XorShiftMultiplyRX And 1");
      await expect(preview).toContainText("--JsonOutput=" + report);
      if (tuned) {
        await expect(preview).toContainText("--FastRangeAsymmetryPreset=Auto --UseCacheSkew");
        await expect(preview).toContainText("--TuneBestGraphOrder=Random --BestGraphShortlistCount=5 --MaxAttempts=128");
        await expect(preview).toContainText("--KeysSubset=0,1,2,777");
      } else {
        await expect(preview).toContainText(bulk ? "--FixedAttempts=128" : "--MaxSolveAttempts=128");
      }
      await expect(preview).not.toContainText(bulk || tuned ? "--MaxSolveAttempts" : "--FixedAttempts");
      await page.getByRole("button", { name: "Run locally" }).click();
      await expect(page.getByRole("status")).toContainText("Process exit code 0", { timeout: 15000 });

      expect(await readdir(output)).toEqual(["results.jsonl"]);
      const lines = (await readFile(report, "utf8")).split("\n");
      expect(lines).toEqual([expect.any(String), ""]);
      const result = JSON.parse(lines[0]);
      expect(result).toMatchObject({
        type: "table_result",
        command: bulk ? "bulk_create" : "table_create",
        keys_name: "HologramWorld-31016",
        number_of_keys: 31016,
        table_create_result: "S_OK",
        solution_found: true
      });
      if (bulk) expect(result.best_coverage_type).toBe("HighestHardwareLocalityScore");
      if (tuned) expect(result.best_coverage_type).toBe("HighestEndpointReadConcentration");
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

test("runner terminals are output-only", async ({ page, request }) => {
  if (process.platform !== "win32") {
    await page.goto("/");
    const launch = await request.post("/api/terminal/start", {
      data: { command: "sh", args: ["-c", 'printf "%s" "$PERFECTHASH_NONINTERACTIVE"'] }
    });
    expect(launch.ok()).toBe(true);
    expect(await readSession(page, (await launch.json()).id)).toBe("1");
  }
  const response = await request.post("/api/terminal/input", {
    data: { id: crypto.randomUUID(), input: "marker" }
  });
  expect(response.status()).toBe(404);
  expect(await response.text()).not.toContain("Session not found");
});

test("a dropped Create request keeps the runner busy until the writer exits", async ({ page, request }) => {
  test.skip(process.platform === "win32", "The test writer uses a POSIX shell.");
  const dir = await mkdtemp(join(tmpdir(), "ph-writer-"));
  const executable = join(dir, "PerfectHashCreate");
  const data = { executable, args: [dir] };
  const release = join(dir, "release");
  try {
    const invalid = await request.post("/api/run", {
      data: { ...data, executable: "ui/package.json/PerfectHashCreate" }
    });
    expect(await invalid.json()).toMatchObject({ started: false });
    const missing = await request.post("/api/run", { data });
    expect(missing.status()).toBe(500);
    expect(await missing.json()).toMatchObject({ started: false });
    await writeFile(executable, [
      "#!/bin/sh",
      'echo started > "$1/ready"',
      'for n in 1 2 3 4 5 6 7 8 9 10; do',
      '  test -e "$1/release" && exit 0',
      '  sleep 1',
      'done'
    ].join("\n"), { mode: 0o700 });
    await page.goto("/");
    await page.evaluate((data) => {
      window.writer = new AbortController();
      fetch("/api/run", {
        method: "POST",
        body: JSON.stringify(data),
        headers: { "Content-Type": "application/json" },
        signal: window.writer.signal
      }).catch(() => {});
    }, data);
    await expect.poll(() => readFile(join(dir, "ready"), "utf8").catch(() => "")).toContain("started");
    await page.evaluate(() => window.writer.abort());
    const run = async () => (await request.post("/api/run", { data })).status();
    expect(await run()).toBe(409);
    const bypass = await request.post("/api/terminal/start", {
      data: { command: executable, args: data.args }
    });
    expect(bypass.status()).toBe(400);
    await writeFile(release, "");
    await expect.poll(run).toBe(200);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("a terminal killed by a signal does not report success", async ({ page, request }) => {
  test.skip(process.platform === "win32", "Windows PTYs do not report POSIX signals.");
  await page.goto("/");
  const response = await request.post("/api/terminal/start", {
    data: { command: "sh", args: ["-c", "trap '' INT TERM; exec sleep 10"] }
  });
  expect(response.ok()).toBe(true);
  const { id } = await response.json();
  const stop = await request.post("/api/terminal/stop", { data: { id } });
  expect(stop.ok()).toBe(true);
  await expect(readSession(page, id)).rejects.toThrow(/Terminal command failed/);
  expect((await request.get("/api/health")).ok()).toBe(true);
});
