import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

// SPEC §10 acceptance: the numbers the site shows match the result files. replay/expected.py
// writes the expected text of every [data-testid] straight from the analysis files.
const expected = JSON.parse(
  readFileSync(new URL("./generated/expected-results.json", import.meta.url), "utf8"),
) as Record<string, string>;

test("every number on the Results page matches the result files", async ({ page }) => {
  await page.goto("./");
  await expect(page.getByTestId("primary-diff")).toBeVisible();
  const shown = await page.locator("[data-testid]").evaluateAll((els) =>
    els.map((el) => [el.getAttribute("data-testid") ?? "", el.textContent.trim()] as const),
  );
  const ids = shown.map(([id]) => id);
  expect(new Set(ids).size, "duplicate data-testid on the page").toBe(ids.length);
  const onPage = Object.fromEntries(shown);
  // Nothing unchecked on the page, nothing expected missing, and every text identical.
  expect(Object.keys(onPage).sort()).toEqual(Object.keys(expected).sort());
  for (const [id, text] of Object.entries(expected)) {
    expect.soft(onPage[id], id).toBe(text);
  }
});

test("secondary numbers are labelled and Haiku numbers carry the fallback caveat", async ({ page }) => {
  await page.goto("./");
  const rows = page.locator("#sec-h ~ .scroll-x table tbody tr");
  await expect(rows.first()).toBeVisible(); // count() does not wait: the data loads over the network
  const n = await rows.count();
  expect(n).toBeGreaterThan(0);
  for (let i = 0; i < n; i++) {
    const row = rows.nth(i);
    await expect(row).toContainText("secondary, not pre-registered");
    if ((await row.locator("th").innerText()).includes("haiku")) {
      await expect(row).toContainText("fallback caveat");
    }
  }
  await expect(page.getByText("seed-set caveat").first()).toBeVisible();
});
