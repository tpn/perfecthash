// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "@playwright/test";

test("navigate across top-level sections", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "PerfectHash UI" })).toBeVisible();

  await page.getByRole("link", { name: "Developer" }).click();
  await expect(
    page.getByRole("heading", { name: "Bootstrap a fresh clone" })
  ).toBeVisible();

  await page.getByRole("link", { name: "Analysis" }).click();
  await expect(
    page.getByRole("heading", { name: "Collect and interpret results" })
  ).toBeVisible();
});

test("command builder updates preview", async ({ page }) => {
  await page.goto("/user/create");
  await page.getByLabel("Command shell").selectOption("posix");
  await page.getByLabel("Keys path").fill("sample.keys");
  await page.getByLabel("Output directory").fill("results");
  await page.getByRole("link", { name: "User" }).click();
  await expect(page.getByTestId("command-preview")).toContainText("./sample.keys ./results");
  await page.getByRole("button", { name: "Bulk Create" }).click();
  await page.getByLabel("Keys directory").fill("keys");

  const preview = page.getByTestId("command-preview");
  await expect(preview).toContainText("PerfectHashBulkCreate");
  await expect(preview).toContainText("./keys ./results");
});

test("cmake configure preview updates", async ({ page }) => {
  await page.goto("/developer/build");
  await expect(
    page.getByRole("heading", { name: "CMake configure" })
  ).toBeVisible();

  const buildDirInput = page.getByLabel("Build directory").first();
  await buildDirInput.fill("build.dev");

  const generatorSelect = page.getByLabel("Generator");
  await generatorSelect.selectOption("Ninja");
  await page.getByLabel("Build type").selectOption("Debug");
  await page.reload();
  await expect(page.getByLabel("Build type")).toHaveValue("Debug");
  await expect(page.getByLabel("Build config").first()).toHaveValue("Debug");
  await page.getByLabel("Build type").selectOption("Release");
  await generatorSelect.selectOption("Ninja Multi-Config");

  const buildTypeSelect = page.getByLabel("Build type");
  await expect(buildTypeSelect).toBeDisabled();

  const configureSection = page.locator("section", {
    has: page.getByRole("heading", { name: "CMake configure" })
  });
  const preview = configureSection.locator("pre.command-preview");
  await expect(preview).toContainText("build.dev");
  await expect(preview).toContainText("Ninja Multi-Config");
  await page.getByLabel("Build profile").selectOption("online-rawdog-jit");
  await expect(preview).toContainText("-DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit");
  await page.reload();
  await expect(page.getByLabel("Build profile")).toHaveValue("online-rawdog-jit");
  await page.getByRole("link", { name: "User" }).click();
  await page.getByLabel("Keys path").fill("example.keys");
  await expect(page.getByText(/Online profiles omit CLI tools/)).toBeVisible();
  const run = page.getByRole("button", { name: "Run locally" });
  await expect(run).toBeDisabled();
  await page.getByLabel("Executable path").fill("full/bin/PerfectHashCreate");
  await expect(run).toBeEnabled();
  await page.goto("/developer/build");
  await page.getByLabel("Google Benchmark suites").check();
  await expect(preview).toContainText("-DBUILD_TESTING=ON");
  await expect(preview).toContainText("-DPERFECTHASH_ENABLE_GBENCH=ON");
  await page.getByLabel("Build profile").selectOption("full");
  await expect(preview).toContainText("-DPERFECTHASH_BUILD_EXES=ON");
  await expect(preview).toContainText("-UPERFECTHASH_ENABLE_LLVM");
  await page.getByLabel("Fresh CMake cache").selectOption("yes");
  await expect(preview).toContainText("--fresh");
  await expect(preview).not.toContainText("-UPERFECTHASH_ENABLE_LLVM");
  await expect(preview).not.toContainText("rm -rf");
  await page.getByRole("link", { name: "User" }).click();
  await expect(page.getByTestId("command-preview")).toContainText("build.dev/bin/Release/PerfectHashCreate");
  await page.goto("/developer/build");
  await buildDirInput.fill("build.second");
  await generatorSelect.selectOption("Ninja");
  await page.getByRole("link", { name: "Test", exact: true }).click();
  const ctest = page.locator("section", { has: page.getByRole("heading", { name: "CTest" }) });
  await ctest.getByLabel("Build directory").fill("./build.dev/");
  await expect(ctest.locator("pre.command-preview")).toContainText("./build.dev/");
  await page.getByRole("link", { name: "User" }).click();
  await expect(page.getByTestId("command-preview")).toContainText("./build.dev/bin/Release/PerfectHashCreate");
});

test("test page honors build defaults", async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("perfecthash.buildDir", "build.dev");
    window.localStorage.setItem("perfecthash.buildConfig", "Debug");
  });

  await page.goto("/developer/test");
  await expect(page.getByRole("heading", { name: "CTest" })).toBeVisible();

  const ctestSection = page.locator("section", {
    has: page.getByRole("heading", { name: "CTest" })
  });
  const preview = ctestSection.locator("pre.command-preview");
  await expect(preview).toContainText("build.dev");
  await expect(preview).toContainText("-C Debug");

  await expect(preview).toContainText("--no-tests=error");
  await expect(preview).not.toContainText("-R ");
  await expect(page.getByLabel("Test regex")).toHaveValue("");
  // An external tree with no recorded generator may be multi-config.
  await page.getByLabel("Build config").selectOption("Release");
  await expect(preview).toContainText("-C Release");
});

test("CTest quotes the preview and sends one raw filter to the runner", async ({ page }) => {
  let streams = 0;
  await page.route("**/api/terminal/start", (route) =>
    route.fulfill({ json: { id: "test-session" } })
  );
  await page.route("**/api/terminal/stream/test-session", (route) => {
    streams++;
    return route.fulfill({
      contentType: "text/event-stream",
      body: 'event: status\ndata: {"state":"exit","ok":true,"exitCode":0}\n\n'
    });
  });

  await page.goto("/developer/test");
  const suite = page.getByLabel("Test suite");
  const regex = page.getByLabel("Test regex");
  const preview = page.locator("section", {
    has: page.getByRole("heading", { name: "CTest" })
  }).locator("pre.command-preview");
  await suite.selectOption({ label: "Create and Bulk Create" });
  await expect(regex).toHaveValue("^perfecthash[.]cli[.](create|bulk)$");
  await suite.selectOption({ label: "FastRange code generation" });
  const filter = "^perfecthash[.]cli[.]codegen[.]fastrange([.]|$)";
  await expect(regex).toHaveValue(filter);
  await expect(preview).toContainText(`-R '${filter}'`);

  const request = page.waitForRequest("**/api/terminal/start");
  await page.getByRole("button", { name: "Run", exact: true }).click();
  const { command, args } = (await request).postDataJSON();
  expect(command).toBe("ctest");
  expect(args.slice(-2)).toEqual(["-R", filter]);

  await expect(page.getByTitle("success")).toBeVisible();
  const streamsAfterExit = streams;
  await regex.fill("^perfecthash[.]cli[.]hash_jit$");
  await expect(suite.locator("option:checked")).toHaveText("Custom");
  await suite.selectOption({ label: "All registered tests" });
  await expect(preview).not.toContainText("-R ");
  expect(streams).toBe(streamsAfterExit);
});

test("a lost stream keeps tests busy until the same session reports exit", async ({ page }) => {
  let attempts = 0;
  await page.route("**/api/terminal/start", (route) =>
    route.fulfill({ json: { id: "pending-test" } })
  );
  await page.route("**/api/terminal/stream/pending-test", (route) => {
    if (++attempts === 1) return route.fulfill({ status: 403 });
    return route.fulfill({
      contentType: "text/event-stream",
      body: 'event: status\ndata: {"state":"exit","ok":true,"exitCode":0}\n\n'
    });
  });
  await page.goto("/developer/test");
  const run = page.getByRole("button", { name: "Run", exact: true });
  await run.click();
  await expect(page.getByRole("alert")).toContainText("The command may still be running");
  await page.getByRole("link", { name: "Developer" }).click();
  await expect(page).toHaveURL(/\/developer\/test$/);
  page.once("dialog", (dialog) => dialog.dismiss());
  await page.getByRole("link", { name: "Build" }).click();
  await expect(page).toHaveURL(/\/developer\/test$/);
  await expect(run).toBeDisabled();
  await expect(page.getByRole("button", { name: "Unit" })).toBeDisabled();
  await page.getByRole("button", { name: "Reconnect" }).click();
  await expect(page.getByTitle("success")).toBeVisible();
  await expect(run).toBeEnabled();
  expect(attempts).toBe(2);
});

test("a closed bootstrap stream stops before creating the environment", async ({ page }) => {
  let starts = 0;
  await page.route("**/api/platform", (route) =>
    route.fulfill({ json: { platform: "linux", install: { command: "mock", args: [] } } })
  );
  await page.route("**/api/terminal/start", (route) => {
    starts++;
    return route.fulfill({ json: { id: "mock-install" } });
  });
  let connections = 0;
  await page.route("**/api/terminal/stream/mock-install", (route) => {
    if (++connections === 1) return route.fulfill({ status: 404 });
    return route.fulfill({
      contentType: "text/event-stream",
      body: 'event: status\ndata: {"state":"exit","ok":true,"exitCode":0}\n\n'
    });
  });
  await page.goto("/developer/environment");
  const bootstrap = page.getByRole("button", { name: "Bootstrap" });
  await page.getByRole("button", { name: "No", exact: true }).click();
  await expect(page.getByText("WITH_RUST=0 mock")).toBeVisible();
  await page.getByRole("button", { name: "Yes", exact: true }).click();
  await expect(page.getByText("WITH_RUST=1 mock")).toBeVisible();
  await bootstrap.click();
  await expect(page.getByText(/Terminal connection lost/)).toBeVisible();
  await expect(page.getByText(/Bootstrap interrupted/)).toBeVisible();
  await expect(bootstrap).toBeDisabled();
  await expect(page.getByRole("button", { name: "Stop session" })).toBeEnabled();
  await page.getByRole("button", { name: "Reconnect" }).click();
  await expect(page.getByTitle("success")).toBeVisible();
  await expect(bootstrap).toBeEnabled();
  expect(starts).toBe(1);
});

test("runner platform sets defaults without overriding the selected generator", async ({ page }) => {
  let release;
  const pending = new Promise((resolve) => { release = resolve; });
  await page.route("**/api/platform", async (route) => {
    await pending;
    await route.fulfill({ json: { platform: "win32" } });
  });
  await page.goto("/user/create");
  await page.getByLabel("Keys path").fill("sample.keys");
  const run = page.getByRole("button", { name: "Run locally" });
  await expect(run).toBeDisabled();
  release();
  await expect(run).toBeEnabled();
  await expect(page.getByLabel("Command shell")).toHaveValue("powershell");
  const preview = page.getByTestId("command-preview");
  await expect(preview).toContainText("build/bin/Release/PerfectHashCreate.exe");
  await page.getByLabel("Command shell").selectOption("posix");
  await expect(run).toBeDisabled();
  await expect(page.getByRole("status")).toContainText("Preview only");
  await expect(page.getByRole("button", { name: "Copy command" })).toBeEnabled();
  await page.goto("/developer/build");
  const generator = page.getByLabel("Generator");
  await expect(generator).toHaveValue("Visual Studio 17 2022");
  await generator.selectOption("Ninja");
  await page.getByRole("link", { name: "User" }).click();
  await expect(preview).toContainText("build/bin/PerfectHashCreate.exe");
  await page.goto("/developer/build");
  await expect(generator).toHaveValue("Ninja");
});

test("Configure waits for the platform and keeps a disconnected build active", async ({ page }) => {
  let release;
  const pending = new Promise((resolve) => { release = resolve; });
  await page.route("**/api/platform", async (route) => {
    await pending;
    await route.fulfill({ json: { platform: "win32" } });
  });
  await page.route("**/api/terminal/start", (route) =>
    route.fulfill({ json: { id: "configure" } })
  );
  await page.route("**/api/terminal/stream/configure", (route) => route.abort());
  await page.goto("/developer/build");
  const configure = page.getByRole("button", { name: "Configure" });
  await expect(configure).toBeDisabled();
  await expect(page.getByLabel("Build profile")).toBeDisabled();
  release();
  await expect(configure).toBeEnabled();
  const start = page.waitForRequest("**/api/terminal/start");
  await configure.click();
  expect((await start).postDataJSON().args).toContain("Visual Studio 17 2022");
  await expect(page.getByRole("button", { name: "Reconnect" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Stop session" })).toBeEnabled();
  await expect(configure).toBeDisabled();
  await expect(page.getByRole("button", { name: "Build", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "I verified it stopped" }).click();
  await expect(configure).toBeEnabled();
});

test("an interrupted start recovers the original process without a retry", async ({ page }) => {
  let starts = 0;
  let requested;
  await page.route("**/api/terminal/start", async (route) => {
    starts++;
    requested = route.request().postDataJSON().id;
    const actual = await route.fetch();
    expect(actual.ok()).toBe(true);
    await route.fulfill({ status: 504, json: { error: "Gateway timeout" } });
  });
  await page.goto("/developer/test");
  const stream = page.waitForRequest("**/api/terminal/stream/*");
  // A missing test directory gives a quick, deterministic CTest failure.
  await page.getByLabel("Build directory").fill("missing-ui-test-directory");
  await page.getByRole("button", { name: "Run", exact: true }).click();
  expect((await stream).url()).toContain("/stream/" + requested);
  await expect(page.getByTitle("error")).toBeVisible();
  expect(starts).toBe(1);
});

test("stopping bootstrap prevents the second step even on a clean exit", async ({ page }) => {
  let starts = 0;
  let exit;
  const stopped = new Promise((resolve) => { exit = resolve; });
  await page.route("**/api/platform", (route) =>
    route.fulfill({ json: { platform: "linux", install: { command: "mock", args: [] } } })
  );
  await page.route("**/api/terminal/start", (route) => {
    starts++;
    return route.fulfill({ json: { id: "interrupt" } });
  });
  await page.route("**/api/terminal/stream/interrupt", async (route) => {
    await stopped;
    await route.fulfill({
      contentType: "text/event-stream",
      body: 'event: status\ndata: {"state":"exit","ok":true,"exitCode":0}\n\n'
    });
  });
  await page.route("**/api/terminal/stop", (route) => {
    exit();
    return route.fulfill({ json: { ok: true } });
  });
  await page.goto("/developer/environment");
  await page.getByRole("button", { name: "Bootstrap" }).click();
  await page.getByRole("button", { name: "Stop session" }).click();
  await expect(page.getByTitle("success")).toBeVisible();
  await expect(page.getByText(/Bootstrap interrupted/)).toBeVisible();
  expect(starts).toBe(1);
});

test("a rejected request before launch leaves Test available for retry", async ({ page }) => {
  await page.route("**/api/terminal/start", (route) =>
    route.fulfill({ status: 403, contentType: "text/plain", body: "Forbidden" })
  );
  await page.goto("/developer/test");
  const run = page.getByRole("button", { name: "Run", exact: true });
  await run.click();
  await expect(page.getByText(/Runner rejected/)).toBeVisible();
  await expect(run).toBeEnabled();
  await expect(page.getByTitle("running")).toHaveCount(0);
});

test("Test can reconnect to the runner without losing its filter", async ({ page }) => {
  await page.route("**/api/platform", (route) => route.fulfill({ status: 503 }));
  await page.goto("/developer/test");
  const run = page.getByRole("button", { name: "Run", exact: true });
  await page.getByLabel("Test regex").fill("my-test");
  await expect(run).toBeDisabled();
  const retry = page.getByRole("button", { name: "Retry connection" });
  await expect(retry).toBeVisible();
  await page.unroute("**/api/platform");
  await retry.click();
  await expect(run).toBeEnabled();
  await expect(page.getByLabel("Test regex")).toHaveValue("my-test");
});

test("Test and Create use the configuration for the selected build tree", async ({ page }) => {
  await page.context().route("**/api/platform", (route) =>
    route.fulfill({ json: { platform: "linux" } })
  );
  const other = await page.context().newPage();
  await other.goto("/developer/test");
  await expect(other.getByLabel("Test regex")).toBeVisible();
  await page.goto("/developer/build");
  const dir = page.getByLabel("Build directory").first();
  const generator = page.getByLabel("Generator");
  await dir.fill("release.multi");
  await generator.selectOption("Ninja Multi-Config");
  await page.getByLabel("Build config").first().selectOption("Release");
  await dir.fill("debug.single");
  await generator.selectOption("Unix Makefiles");
  await page.getByLabel("Build type").selectOption("Debug");

  const preview = other.locator("pre.command-preview").first();
  await other.getByLabel("Build directory").fill("debug.single");
  await expect(preview).toContainText("debug.single -C Debug");
  await expect(other.getByLabel("Build config")).toBeDisabled();
  await other.getByLabel("Build directory").fill("release.multi");
  await expect(preview).toContainText("release.multi -C Release");
  await page.goto("/user/create");
  await expect(page.getByTestId("command-preview")).toContainText("release.multi/bin/Release/PerfectHashCreate");

  await page.goto("/developer/test");
  await page.getByLabel("Build config").selectOption("RelWithDebInfo");
  await page.goto("/developer/build");
  await expect(page.getByLabel("Build config").first()).toHaveValue("RelWithDebInfo");
  await expect(other.getByLabel("Build config")).toHaveValue("RelWithDebInfo");
  await dir.fill("./debug.single/");
  await expect(page.getByLabel("Build type")).toHaveValue("Debug");
  await expect(page.locator("pre.command-preview").first()).toContainText("-DCMAKE_BUILD_TYPE=Debug");
});

for (const failure of ["blocked", "quota"]) {
  test(`Test and Create retain the build when storage fails (${failure})`, async ({ page }) => {
    await page.addInitScript((mode) => {
      if (mode === "blocked") {
        Object.defineProperty(window, "localStorage", {
          get() { throw new DOMException("Blocked", "SecurityError"); }
        });
      } else {
        localStorage.setItem("perfecthash.buildDir", "old.release");
        Storage.prototype.setItem = () => { throw new DOMException("Full", "QuotaExceededError"); };
      }
    }, failure);
    await page.goto("/developer/build");
    await page.getByLabel("Build directory").first().fill("new.multi");
    await page.getByLabel("Generator").selectOption("Ninja Multi-Config");
    await page.getByLabel("Build config").first().selectOption("Debug");
    await page.getByRole("link", { name: "Test", exact: true }).click();
    await expect(page.locator("pre.command-preview").first()).toContainText("new.multi -C Debug");
    await page.getByRole("link", { name: "User" }).click();
    await expect(page.getByTestId("command-preview")).toContainText("new.multi/bin/Debug/PerfectHashCreate");
    await page.getByRole("link", { name: "Developer" }).click();
    await page.getByRole("link", { name: "Build", exact: true }).click();
    await page.getByLabel("Build directory").first().clear();
    await page.getByRole("link", { name: "User" }).click();
    await expect(page.getByTestId("command-preview")).toContainText("build/bin/");
  });
}

test("only a successful Configure confirms the default generator", async ({ page }) => {
  await page.route("**/api/platform", (route) =>
    route.fulfill({ json: { platform: "linux" } })
  );
  await page.route("**/api/terminal/start", (route) =>
    route.fulfill({ json: { id: "configure" } })
  );
  let ok = false;
  let disconnected = false;
  await page.route("**/api/terminal/stream/configure", (route) =>
    disconnected ? route.abort() : route.fulfill({
      contentType: "text/event-stream",
      body: `event: status\ndata: {"state":"exit","ok":${ok},"exitCode":${ok ? 0 : 1}}\n\n`
    })
  );
  for (const success of [false, true]) {
    ok = success;
    disconnected = success;
    await page.goto("/developer/build");
    await page.getByLabel("Build directory").first().fill("external");
    await page.getByLabel("Build type").selectOption("Debug");
    await page.getByRole("button", { name: "Configure" }).click();
    if (success) {
      const reconnect = page.getByRole("button", { name: "Reconnect" });
      await expect(reconnect).toBeVisible();
      await page.getByLabel("Build directory").first().fill("another");
      disconnected = false;
      await reconnect.click();
    }
    await expect(page.getByTitle(ok ? "success" : "error")).toBeVisible();
    await page.getByRole("link", { name: "Test", exact: true }).click();
    await expect(page.getByRole("heading", { name: "CTest" })).toBeVisible();
    if (success) {
      await expect(page.getByLabel("Build directory")).toHaveValue("another");
      await page.getByLabel("Build directory").fill("external");
    }
    await expect(page.getByLabel("Build config")).toBeEnabled({ enabled: !ok });
  }
});

test("terminal replay replaces writes still queued before reconnect", async ({ page }) => {
  await page.route("**/api/platform", (route) =>
    route.fulfill({ json: { platform: "linux" } })
  );
  await page.route("**/api/terminal/start", (route) =>
    route.fulfill({ json: { id: "queued-output" } })
  );
  await page.addInitScript(() => {
    window.EventSource = class extends EventTarget {
      constructor() {
        super();
        window.testStream = this;
      }
      close() {}
    };
  });
  await page.goto("/developer/test");
  await page.getByRole("button", { name: "Run", exact: true }).click();
  const rows = page.locator(".xterm-rows");
  await expect(rows).toBeVisible();

  // Keep the first write, reconnect and replay in one task so xterm
  // cannot drain its asynchronous queue before the second open.
  await page.evaluate(() => {
    const stream = window.testStream;
    const emit = (type, payload) => stream.dispatchEvent(
      new MessageEvent(type, { data: JSON.stringify(payload) })
    );
    const diagnostic = "build-diagnostic\r\n";
    stream.onopen();
    emit("output", { chunk: diagnostic + "\x1b[" });
    stream.onopen();
    emit("output", { chunk: diagnostic + "end-of-replay\r\n" });
    emit("status", { state: "exit", ok: true, exitCode: 0 });
  });

  await expect(rows).toContainText("end-of-replay");
  expect((await rows.textContent()).match(/build-diagnostic/g)).toHaveLength(1);
});

test("Create shows the submitted command when another tab changes trees", async ({ page }) => {
  const other = await page.context().newPage();
  await other.goto("/developer/test");
  await page.goto("/user/create");
  await page.getByLabel("Keys path").fill("sample.keys");
  const preview = page.getByTestId("command-preview");
  await other.getByLabel("Build directory").fill("first.tree");
  await expect(preview).toContainText("first.tree/bin/");
  const before = await preview.textContent();
  await page.route("**/api/run", async (route) => {
    await other.getByLabel("Build directory").fill("alternate");
    await route.fulfill({ json: { exitCode: 0, durationMs: 1 } });
  });
  const start = page.waitForRequest("**/api/run");
  await page.getByRole("button", { name: "Run locally" }).click();
  const { executable } = (await start).postDataJSON();
  await expect(page.getByText(/Process exit code 0/)).toBeVisible();
  expect(before).toContain(executable);
  await expect(preview).toHaveText(before);
  await page.getByRole("button", { name: "Run locally" }).click();
  await expect(page.getByText(/The selected build changed/)).toBeVisible();
  await expect(preview).toContainText("alternate/bin/");
  await page.getByRole("button", { name: "Run locally" }).click();
  await expect(page.getByText(/Process exit code 0/)).toBeVisible();
  await page.getByRole("button", { name: "Reset defaults" }).click();
  await expect(preview).toContainText("<keys-path>");
  await expect(page.getByRole("button", { name: "Run locally" })).toBeDisabled();
});
