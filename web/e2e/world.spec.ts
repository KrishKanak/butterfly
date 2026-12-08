import { existsSync, readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

// SPEC §10 acceptance for the World page: for every exported episode, each number and label
// shown matches the FULL export (exact engine replay), via replay/expected.py.
const path = new URL("./generated/expected-world.json", import.meta.url);
const expected = existsSync(path)
  ? (JSON.parse(readFileSync(path, "utf8")) as Record<string, Record<string, string>>)
  : {};

for (const [episode, want] of Object.entries(expected)) {
  test(`world page matches the export: ${episode}`, async ({ page }) => {
    await page.goto(`./#world/${encodeURIComponent(episode)}`);
    await expect(page.getByTestId("w-score")).toBeVisible();
    const shown = await page.locator("main [data-testid^='w-']").evaluateAll((els) =>
      els.map((el) => [el.getAttribute("data-testid") ?? "", el.textContent.trim()] as const),
    );
    const ids = shown.map(([id]) => id);
    expect(new Set(ids).size, "duplicate data-testid").toBe(ids.length);
    const onPage = Object.fromEntries(shown);
    expect(Object.keys(onPage).sort()).toEqual(Object.keys(want).sort());
    for (const [id, text] of Object.entries(want)) expect.soft(onPage[id], id).toBe(text);
  });
}

// Chart hover text uses the same values as the day table (first, middle and last day).
test("chart tooltips agree with the day table", async ({ page }) => {
  const [episode, want] = Object.entries(expected)[0] ?? [];
  test.skip(!episode || !want, "no episodes exported");
  if (!episode || !want) return;
  await page.goto(`./#world/${encodeURIComponent(episode)}`);
  const lastDay = Math.max(...Object.keys(want).filter((k) => k.endsWith("-storage") && k.startsWith("w-day-")).map((k) => Number(k.split("-")[2])));
  for (const day of [0, Math.floor(lastDay / 2), lastDay]) {
    await page.locator(`[data-testid='chart-storage'] rect[data-day='${String(day)}']`).hover();
    const tip = page.getByTestId("chart-storage-tooltip");
    await expect(tip).toContainText(`day ${String(day)}: storage ${want[`w-day-${String(day)}-storage`] ?? "?"} ML`);
    await expect(tip).toContainText(`saw ${want[`w-day-${String(day)}-observed`] ?? "?"} ML`);
    await page.locator(`[data-testid='chart-budget'] rect[data-day='${String(day)}']`).hover();
    await expect(page.getByTestId("chart-budget-tooltip")).toContainText(`budget left ${want[`w-day-${String(day)}-budget`] ?? "?"}`);
    await page.locator(`[data-testid='chart-supply'] rect[data-day='${String(day)}']`).hover();
    await expect(page.getByTestId("chart-supply-tooltip")).toContainText(
      `demand ${want[`w-day-${String(day)}-demand`] ?? "?"} ML, supplied ${want[`w-day-${String(day)}-served`] ?? "?"} ML`,
    );
  }
});

test("an unknown episode name is reported on the World page", async ({ page }) => {
  await page.goto("./#world/no-such-episode");
  await expect(page.getByTestId("world-not-found")).toBeVisible();
});

test("charts can be read with the keyboard", async ({ page }) => {
  const [episode, want] = Object.entries(expected)[0] ?? [];
  test.skip(!episode || !want, "no episodes exported");
  if (!episode || !want) return;
  await page.goto(`./#world/${encodeURIComponent(episode)}`);
  await page.locator("[data-testid='chart-storage'] svg").focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  await expect(page.getByTestId("chart-storage-tooltip")).toContainText(`day 2: storage ${want["w-day-2-storage"] ?? "?"} ML`);
  await page.keyboard.press("End");
  await expect(page.getByTestId("chart-storage-tooltip")).toContainText(/^day \d+: storage/);
});

test("the World page does not scroll sideways on a 390 px screen", async ({ page }) => {
  const [episode] = Object.keys(expected);
  test.skip(!episode, "no episodes exported");
  await page.setViewportSize({ width: 390, height: 800 });
  await page.goto(`./#world/${encodeURIComponent(episode ?? "")}`);
  await expect(page.getByTestId("w-score")).toBeVisible();
  const width = await page.evaluate(() => document.documentElement.scrollWidth);
  expect(width).toBeLessThanOrEqual(390);
});
