// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

test("the advisor clears an oversized CHM request and recovers", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 800 });
  const assets = new URL("../../docs/guide/assets/", import.meta.url);
  await page.route("**/advisor?*", route => route.fulfill({
    contentType: "text/html",
    body: "<!doctype html><main data-ph-advisor></main>"
  }));
  await page.goto("/advisor?lifecycle=offline-codegen&key_domain=u64-dense&keys=256");
  await page.addStyleTag({ path: fileURLToPath(new URL("ph-advisor.css", assets)) });
  for (const name of ["advisor-data.js", "ph-advisor.js"]) {
    await page.addScriptTag({ path: fileURLToPath(new URL(name, assets)) });
  }

  const input = page.getByLabel("Exact distinct key count");
  for (const count of [256, 2000000001, 2000000000]) {
    const valid = count <= 2000000000;
    await input.fill(String(count));
    await input.blur();

    const state = await page.evaluate(() => window.PerfectHashAdvisor.getState());
    expect(state.key_count).toBe(count);
    expect(state.recommendation !== null).toBe(valid);
    if (valid) {
      const rec = state.recommendation;
      const table = `input64_Chm01_${rec.hash_function}_And`;
      expect(rec.primary_header).toBe(`out/${table}_Native64/${table}_Unity.c`);
      expect(rec.snippets.c_cpp).toContain(`#include "${rec.primary_header}"`);
      const badges = page.locator("[data-rec-badges]");
      await expect(badges).toContainText(rec.primary_header);
      expect(await badges.evaluate(el => el.scrollWidth > el.clientWidth)).toBe(false);
    }
    const json = await page.locator("#ph-advisor-output").textContent();
    expect(JSON.parse(json)).toEqual(state.recommendation);
    for (const panel of ["pipeline-wrap", "details-grid", "outputs"]) {
      await expect(page.locator(`.ph-advisor-${panel}`)).toBeVisible({ visible: valid });
    }
    for (const action of ["copy-code", "copy-advise-cmd"]) {
      await expect(page.locator(`[data-action="${action}"]`)).toBeEnabled({ enabled: valid });
    }
  }
});
