import { existsSync, readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

// Polish check: no page scrolls sideways on a 390 px phone screen, for every exported episode on
// every page that shows it. Wide tables scroll inside their own (keyboard-focusable) boxes.
const idxPath = new URL("../public/data/index.json", import.meta.url);
const index = existsSync(idxPath)
  ? (JSON.parse(readFileSync(idxPath, "utf8")) as { episodes: { file: string; variant: string }[] })
  : { episodes: [] };
const stems = index.episodes.map((e) => ({ stem: e.file.replace(/^episodes\//, "").replace(/\.json$/, ""), variant: e.variant }));
const routes = [
  "#results",
  ...stems.map((s) => `#world/${s.stem}`),
  ...stems.filter((s) => s.variant === "B" || s.variant === "D").map((s) => `#console/${s.stem}`),
  ...stems.filter((s) => s.variant === "C" || s.variant === "D").map((s) => `#timeline/${s.stem}`),
  ...stems.map((s) => `#city/${s.stem}/45`),
];

test("no page scrolls sideways at 390 px", async ({ page }) => {
  test.setTimeout(240_000);
  await page.setViewportSize({ width: 390, height: 800 });
  for (const r of routes) {
    await page.goto(`./${r}`);
    await expect(page.locator("main h1")).toBeVisible();
    await page.waitForLoadState("networkidle");
    const w = await page.evaluate(() => document.documentElement.scrollWidth);
    expect.soft(w, r).toBeLessThanOrEqual(390);
  }
});

test("scrolling table boxes can be reached with the keyboard", async ({ page }) => {
  await page.goto("./#results");
  const boxes = page.locator(".scroll-x");
  await expect(boxes.first()).toBeVisible(); // wait for the data to load before counting
  for (const t of await boxes.evaluateAll((els) => els.map((e) => e.getAttribute("tabindex")))) expect(t).toBe("0");
});
